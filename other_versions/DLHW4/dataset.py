"""Dataset utilities for the rain/snow image restoration task.

Training pairs are stored as ``rain-i.png`` / ``rain_clean-i.png`` and
``snow-i.png`` / ``snow_clean-i.png``. The test set contains anonymously
named images (``0.png`` ... ``99.png``) with no degradation-type hint, so a
single model must handle both.
"""
import glob
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def list_degraded(degraded_dir):
    """Returns the sorted list of rain and snow degraded image paths."""
    files = []
    for prefix in ('rain', 'snow'):
        files += sorted(glob.glob(os.path.join(degraded_dir, f'{prefix}-*.png')))
    return files


def _clean_path(degraded_path, clean_dir):
    """Maps a degraded image path to its clean counterpart."""
    name = os.path.basename(degraded_path)
    if name.startswith('rain-'):
        clean_name = name.replace('rain-', 'rain_clean-')
    elif name.startswith('snow-'):
        clean_name = name.replace('snow-', 'snow_clean-')
    else:
        raise ValueError(f'Unexpected degraded file name: {name}')
    return os.path.join(clean_dir, clean_name)


def _to_tensor(image_np):
    """Converts an ``(H, W, C)`` uint8 array to a ``(C, H, W)`` float tensor."""
    # ``.copy()`` yields a contiguous, writable array (PIL views are read-only).
    tensor = torch.from_numpy(image_np.copy()).permute(2, 0, 1)
    return tensor.float() / 255.0


class RainSnowDataset(Dataset):
    """Paired degraded/clean images.

    In training mode a random patch is cropped and a random geometric
    augmentation (flips + 90-degree rotations) is applied. In evaluation
    mode the full image is returned unchanged.
    """

    def __init__(self, degraded_dir, clean_dir, patch_size=128, train=True, files=None):
        self.files = files if files is not None else list_degraded(degraded_dir)
        if not self.files:
            raise RuntimeError(f'No degraded images found in {degraded_dir}')
        self.clean_dir = clean_dir
        self.patch_size = patch_size
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        deg_path = self.files[idx]
        clean_path = _clean_path(deg_path, self.clean_dir)
        degraded = np.asarray(Image.open(deg_path).convert('RGB'))
        clean = np.asarray(Image.open(clean_path).convert('RGB'))

        if self.train:
            degraded, clean = self._random_crop(degraded, clean)
            degraded, clean = self._augment(degraded, clean)

        return _to_tensor(degraded), _to_tensor(clean)

    def _random_crop(self, degraded, clean):
        h, w, _ = degraded.shape
        ps = self.patch_size
        if h < ps or w < ps:
            degraded = np.asarray(Image.fromarray(degraded).resize((ps, ps), Image.BICUBIC))
            clean = np.asarray(Image.fromarray(clean).resize((ps, ps), Image.BICUBIC))
            return degraded, clean
        top = random.randint(0, h - ps)
        left = random.randint(0, w - ps)
        degraded = degraded[top:top + ps, left:left + ps]
        clean = clean[top:top + ps, left:left + ps]
        return degraded, clean

    @staticmethod
    def _augment(degraded, clean):
        if random.random() < 0.5:                       # horizontal flip
            degraded, clean = degraded[:, ::-1], clean[:, ::-1]
        if random.random() < 0.5:                       # vertical flip
            degraded, clean = degraded[::-1], clean[::-1]
        k = random.randint(0, 3)                        # 0/90/180/270-degree rotation
        if k:
            degraded = np.rot90(degraded, k)
            clean = np.rot90(clean, k)
        return degraded, clean


class TestDataset(Dataset):
    """Loads test degraded images, returning each image with its file name."""

    def __init__(self, test_dir):
        self.files = sorted(
            glob.glob(os.path.join(test_dir, '*.png')),
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
        )
        if not self.files:
            raise RuntimeError(f'No test images found in {test_dir}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        image = np.asarray(Image.open(path).convert('RGB'))
        return _to_tensor(image), os.path.basename(path)
