"""Inference script: produces the ``pred.npz`` submission file (v4).

Examples:
    # auto: ensembles checkpoints/best*.pth (or best.pth if v3-style)
    python inference.py

    # explicit ensemble (top-3 + the EMA from last.pth)
    python inference.py \
        --ckpts checkpoints/best1.pth checkpoints/best2.pth \
                checkpoints/best3.pth checkpoints/last.pth --use_ema

What's new in v4 (vs v3)
------------------------
* Default `--ckpts` auto-discovers `checkpoints/best*.pth` so the top-K
  snapshots saved by training are ensembled out of the box.
* Fallback `--dim` now defaults to **64** (the v4 model width).
* All v3 features kept: per-checkpoint `model_kwargs` rebuild, optional
  `--use_ema`, 8-way TTA, optional tiled inference, pred.npz auto-verify.
"""
import argparse
import glob
import os
import re

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import TestDataset
from model import PromptIR


def pad_to_multiple(x, multiple=8):
    """Reflection-pads ``x`` so its H and W are divisible by ``multiple``."""
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
    return x, h, w


@torch.no_grad()
def restore(model, x, tta=True):
    """Restore one batch of images (optionally with 8-way geometric TTA)."""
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
    if tile >= length:
        return [0]
    coords = list(range(0, length - tile + 1, stride))
    if coords[-1] != length - tile:
        coords.append(length - tile)
    return coords


def _blend_window(th, tw, device):
    wy = torch.hann_window(th, periodic=False, device=device).clamp_min(1e-3)
    wx = torch.hann_window(tw, periodic=False, device=device).clamp_min(1e-3)
    return (wy[:, None] * wx[None, :]).view(1, 1, th, tw)


@torch.no_grad()
def tiled_restore(model, x, tile=0, overlap=32, tta=True):
    """Whole-image restore, or tile-by-tile with a Hann blend window."""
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
    """Sanity check: keys 0..N-1, shape (3, H, W), uint8."""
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


def load_model(ckpt_path, device, use_ema, fallback_dim):
    """Load a single checkpoint into a freshly-built PromptIR."""
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        if use_ema and 'ema' in ckpt:
            state_dict = ckpt['ema']
            tag = 'EMA'
        else:
            state_dict = ckpt['model']
            tag = 'model'
        model_kwargs = ckpt.get('model_kwargs', {'dim': fallback_dim})
    else:
        state_dict = ckpt
        model_kwargs = {'dim': fallback_dim}
        tag = 'model'
    m = PromptIR(**model_kwargs).to(device)
    m.load_state_dict(state_dict)
    m.eval()
    print(f'Loaded {ckpt_path} [{tag}] | kwargs={model_kwargs}')
    return m


def _auto_discover_ckpts(ckpt_dir='checkpoints'):
    """Pick up the top-K best*.pth (sorted by trailing number) or fall back
    to best.pth for v3-style runs."""
    best_files = glob.glob(os.path.join(ckpt_dir, 'best[0-9]*.pth'))
    if best_files:
        return sorted(best_files,
                      key=lambda p: int(re.search(r'(\d+)', os.path.basename(p)).group(1)))
    legacy = os.path.join(ckpt_dir, 'best.pth')
    if os.path.exists(legacy):
        return [legacy]
    return []


def parse_args():
    # allow_abbrev=False stops argparse from prefix-matching --ckpt to
    # --ckpts/--ckpt_dir; we expose --ckpt as an explicit alias instead.
    parser = argparse.ArgumentParser(description='Generate pred.npz for submission.',
                                     allow_abbrev=False)
    parser.add_argument('--data_root', default='../DLHW4/hw4_realse_dataset')
    parser.add_argument('--ckpts', '--ckpt', nargs='+', default=None, dest='ckpts',
                        help='Checkpoints to ensemble. If omitted, auto-discovers '
                             'checkpoints/best*.pth. (`--ckpt` is an alias.)')
    parser.add_argument('--ckpt_dir', default='checkpoints',
                        help='Directory scanned when --ckpts is omitted.')
    parser.add_argument('--use_ema', action='store_true',
                        help='Prefer EMA weights from each checkpoint when available.')
    parser.add_argument('--output', default='pred.npz')
    parser.add_argument('--no_tta', action='store_true', help='Disable test-time augmentation.')
    parser.add_argument('--tile', type=int, default=0,
                        help='Tile size for patch-based inference (0 = whole image).')
    parser.add_argument('--tile_overlap', type=int, default=32)
    parser.add_argument('--dim', type=int, default=64,
                        help='Fallback PromptIR width if a checkpoint lacks model_kwargs.')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    test_dir = os.path.join(args.data_root, 'test', 'degraded')
    loader = DataLoader(TestDataset(test_dir), batch_size=1, shuffle=False, num_workers=4)

    ckpts = args.ckpts or _auto_discover_ckpts(args.ckpt_dir)
    if not ckpts:
        raise FileNotFoundError(f'No checkpoints found. Pass --ckpts or place '
                                f'best*.pth in {args.ckpt_dir}.')
    models = [load_model(p, device, args.use_ema, args.dim) for p in ckpts]
    print(f'Ensembling {len(models)} model(s) with '
          f'{"no TTA" if args.no_tta else "8-way TTA"}.')

    use_amp = device.type == 'cuda'
    predictions = {}
    with torch.no_grad():
        for degraded, name in loader:
            degraded = degraded.to(device)
            with torch.autocast('cuda', enabled=use_amp):
                outs = [tiled_restore(m, degraded, tile=args.tile,
                                      overlap=args.tile_overlap, tta=not args.no_tta)
                        for m in models]
                restored = torch.stack(outs, dim=0).mean(dim=0)
            restored = restored.float()[0].cpu().numpy()           # (3, H, W) in [0, 1]
            restored = (restored * 255.0).round().clip(0, 255).astype(np.uint8)
            predictions[name[0]] = restored

    np.savez(args.output, **predictions)
    print(f'Saved {len(predictions)} restored images to {args.output}')
    verify_npz(args.output, expected=len(predictions))


if __name__ == '__main__':
    main()
