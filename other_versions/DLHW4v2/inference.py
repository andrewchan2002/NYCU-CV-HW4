"""Inference script: produces the ``pred.npz`` submission file (v2).

Example:
    python inference.py --ckpt checkpoints/best.pth --output pred.npz

The output is a NumPy archive whose keys are the test file names
(``0.png`` ... ``99.png``) and whose values are the restored images stored
as ``uint8`` arrays of shape ``(3, H, W)`` in RGB order, matching the
competition spec.

Improvements over v1
--------------------
* The model architecture is rebuilt from the config stored in the
  checkpoint, so a custom ``--dim`` used at training time still loads.
* 8-way geometric self-ensemble (test-time augmentation) by default.
* Optional tiled inference with overlap + a smooth blend window, for
  images larger than the GPU can process in one pass (``--tile``).
* The saved ``pred.npz`` is verified automatically (keys / shape / dtype).
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import TestDataset
from model import PromptIR


def pad_to_multiple(x, multiple=8):
    """Reflection-pads ``x`` so its height and width are divisible by ``multiple``."""
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
    return x, h, w


@torch.no_grad()
def restore(model, x, tta=True):
    """Restores a batch of degraded images.

    With ``tta=True`` the image is restored under all 8 combinations of
    90-degree rotations and horizontal flips, and the inverse-transformed
    results are averaged (geometric self-ensemble).
    """
    x, h, w = pad_to_multiple(x, multiple=8)

    if not tta:
        return model(x)[:, :, :h, :w].clamp(0.0, 1.0)

    outputs = []
    for k in range(4):
        for flip in (False, True):
            t = torch.rot90(x, k, dims=(2, 3))
            if flip:
                t = torch.flip(t, dims=(3,))
            out = model(t)
            if flip:
                out = torch.flip(out, dims=(3,))
            out = torch.rot90(out, -k, dims=(2, 3))
            outputs.append(out)
    averaged = torch.stack(outputs, dim=0).mean(dim=0)
    return averaged[:, :, :h, :w].clamp(0.0, 1.0)


def _tile_coords(length, tile, stride):
    """Start coordinates that tile ``length`` with the last tile flush to the edge."""
    if tile >= length:
        return [0]
    coords = list(range(0, length - tile + 1, stride))
    if coords[-1] != length - tile:
        coords.append(length - tile)
    return coords


def _blend_window(th, tw, device):
    """2D Hann window used to feather overlapping tiles (no seam artefacts)."""
    wy = torch.hann_window(th, periodic=False, device=device).clamp_min(1e-3)
    wx = torch.hann_window(tw, periodic=False, device=device).clamp_min(1e-3)
    return (wy[:, None] * wx[None, :]).view(1, 1, th, tw)


@torch.no_grad()
def tiled_restore(model, x, tile=0, overlap=32, tta=True):
    """Restores ``x`` whole, or tile-by-tile with overlap if ``tile`` is set.

    The test images are 256x256 and fit easily, so ``tile=0`` (whole-image)
    is the default. Tiling is provided to keep inference robust for
    arbitrary, larger image sizes.
    """
    _, _, height, width = x.shape
    if tile <= 0 or (tile >= height and tile >= width):
        return restore(model, x, tta)

    th, tw = min(tile, height), min(tile, width)
    stride_h, stride_w = max(1, th - overlap), max(1, tw - overlap)
    window = _blend_window(th, tw, x.device)

    out = torch.zeros_like(x)
    weight = torch.zeros((1, 1, height, width), device=x.device)
    for top in _tile_coords(height, th, stride_h):
        for left in _tile_coords(width, tw, stride_w):
            patch = x[:, :, top:top + th, left:left + tw]
            restored = restore(model, patch, tta)
            out[:, :, top:top + th, left:left + tw] += restored * window
            weight[:, :, top:top + th, left:left + tw] += window
    return (out / weight).clamp(0.0, 1.0)


def verify_npz(path, expected=100):
    """Checks the submission archive: keys 0..N-1, shape (3,H,W), uint8."""
    data = np.load(path)
    keys = set(data.files)
    ok = True

    missing = [f'{i}.png' for i in range(expected) if f'{i}.png' not in keys]
    if missing:
        print(f'  FAIL: missing keys: {missing[:10]}{" ..." if len(missing) > 10 else ""}')
        ok = False

    for k in data.files:
        arr = data[k]
        if arr.ndim != 3 or arr.shape[0] != 3:
            print(f'  FAIL: {k} has shape {arr.shape}, expected (3, H, W)')
            ok = False
        if arr.dtype != np.uint8:
            print(f'  FAIL: {k} has dtype {arr.dtype}, expected uint8')
            ok = False

    print(f'  {len(data.files)} images | verification {"PASSED" if ok else "FAILED"}')
    return ok


def parse_args():
    parser = argparse.ArgumentParser(description='Generate pred.npz for submission.')
    parser.add_argument('--data_root', default='../DLHW4/hw4_realse_dataset')
    parser.add_argument('--ckpt', default='checkpoints/best.pth')
    parser.add_argument('--output', default='pred.npz')
    parser.add_argument('--no_tta', action='store_true', help='Disable test-time augmentation.')
    parser.add_argument('--tile', type=int, default=0,
                        help='Tile size for patch-based inference (0 = whole image).')
    parser.add_argument('--tile_overlap', type=int, default=32)
    parser.add_argument('--dim', type=int, default=48,
                        help='Fallback PromptIR width if the checkpoint lacks a config.')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    test_dir = os.path.join(args.data_root, 'test', 'degraded')
    loader = DataLoader(TestDataset(test_dir), batch_size=1, shuffle=False, num_workers=4)

    ckpt = torch.load(args.ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
        model_kwargs = ckpt.get('model_kwargs', {'dim': args.dim})
    else:
        state_dict = ckpt
        model_kwargs = {'dim': args.dim}

    model = PromptIR(**model_kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f'Loaded checkpoint: {args.ckpt} | model_kwargs={model_kwargs}')

    use_amp = device.type == 'cuda'
    predictions = {}
    with torch.no_grad():
        for degraded, name in loader:
            degraded = degraded.to(device)
            with torch.autocast('cuda', enabled=use_amp):
                restored = tiled_restore(model, degraded, tile=args.tile,
                                         overlap=args.tile_overlap, tta=not args.no_tta)
            restored = restored.float()[0].cpu().numpy()           # (3, H, W) in [0, 1]
            restored = (restored * 255.0).round().clip(0, 255).astype(np.uint8)
            predictions[name[0]] = restored

    np.savez(args.output, **predictions)
    print(f'Saved {len(predictions)} restored images to {args.output}')
    verify_npz(args.output, expected=len(predictions))


if __name__ == '__main__':
    main()
