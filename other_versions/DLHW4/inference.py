"""Inference script: produces the ``pred.npz`` submission file.

Example:
    python inference.py --ckpt checkpoints/best.pth --output pred.npz

The output is a NumPy archive whose keys are the test file names
(``0.png`` ... ``99.png``) and whose values are the restored images stored
as ``uint8`` arrays of shape ``(3, H, W)``, matching the competition spec.
Test-time augmentation (8-way geometric self-ensemble) is enabled by
default and typically adds a few tenths of a dB of PSNR.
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


def parse_args():
    parser = argparse.ArgumentParser(description='Generate pred.npz for submission.')
    parser.add_argument('--data_root', default='hw4_realse_dataset')
    parser.add_argument('--ckpt', default='checkpoints/best.pth')
    parser.add_argument('--output', default='pred.npz')
    parser.add_argument('--no_tta', action='store_true', help='Disable test-time augmentation.')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    test_dir = os.path.join(args.data_root, 'test', 'degraded')
    loader = DataLoader(TestDataset(test_dir), batch_size=1, shuffle=False, num_workers=4)

    model = PromptIR().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    print(f'Loaded checkpoint: {args.ckpt}')

    use_amp = device.type == 'cuda'
    predictions = {}
    with torch.no_grad():
        for degraded, name in loader:
            degraded = degraded.to(device)
            with torch.autocast('cuda', enabled=use_amp):
                restored = restore(model, degraded, tta=not args.no_tta)
            restored = restored.float()[0].cpu().numpy()           # (3, H, W) in [0, 1]
            restored = (restored * 255.0).round().clip(0, 255).astype(np.uint8)
            predictions[name[0]] = restored

    np.savez(args.output, **predictions)
    print(f'Saved {len(predictions)} restored images to {args.output}')


if __name__ == '__main__':
    main()
