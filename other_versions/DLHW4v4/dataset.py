"""Dataset utilities for the rain/snow image restoration task (v2).

Training pairs are stored as ``rain-i.png`` / ``rain_clean-i.png`` and
``snow-i.png`` / ``snow_clean-i.png``. The test set contains anonymously
named images (``0.png`` ... ``99.png``) with no degradation-type hint, so a
single model must handle both.

Improvements over v1
--------------------
* ``split_train_val`` performs a *degradation-balanced* train/val split, so
  the held-out set always contains an equal number of rain and snow images.
* ``RainSnowDataset`` supports a ``repeat`` factor (more random crops per
  epoch -> more gradient steps) and an optional in-memory cache (the dataset
  is small, so caching removes the PNG-decode bottleneck).
"""
import glob
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def list_degraded(degraded_dir, prefixes=('rain', 'snow')):
    """Returns the sorted list of rain and snow degraded image paths."""
    files = []
    for prefix in prefixes:
        files += sorted(glob.glob(os.path.join(degraded_dir, f'{prefix}-*.png')))
    return files


def split_train_val(degraded_dir, val_size=100, seed=42):
    """Degradation-balanced train/validation split.

    Half of ``val_size`` rain images and half snow images are held out, so
    the validation PSNR reflects performance on *both* degradations equally
    instead of whatever ratio a global shuffle happens to produce.
    """
    rain = sorted(glob.glob(os.path.join(degraded_dir, 'rain-*.png')))
    snow = sorted(glob.glob(os.path.join(degraded_dir, 'snow-*.png')))
    if not rain or not snow:
        raise RuntimeError(f'Expected rain-*.png and snow-*.png in {degraded_dir}')
    rng = random.Random(seed)
    rng.shuffle(rain)
    rng.shuffle(snow)
    half = val_size // 2
    val_files = rain[:half] + snow[:half]
    train_files = rain[half:] + snow[half:]
    return train_files, val_files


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

    Args:
        repeat: In training mode the dataset reports ``len(files) * repeat``
            samples, so each epoch draws several independent random crops per
            image -- more gradient steps per epoch without changing the data.
        cache: If True, decode every PNG once into RAM. The dataset is small
            (~1 GB) so this removes the disk/decode bottleneck.
    """

    def __init__(self, degraded_dir, clean_dir, patch_size=192, train=True,
                 files=None, repeat=1, cache=True):
        self.files = files if files is not None else list_degraded(degraded_dir)
        if not self.files:
            raise RuntimeError(f'No degraded images found in {degraded_dir}')
        self.clean_dir = clean_dir
        self.patch_size = patch_size
        self.train = train
        self.repeat = repeat if train else 1
        self.cache = cache
        self._cache = {}
        if cache:
            for deg_path in self.files:
                self._cache[deg_path] = (
                    self._load(deg_path),
                    self._load(_clean_path(deg_path, clean_dir)),
                )

    @staticmethod
    def _load(path):
        return np.asarray(Image.open(path).convert('RGB'))

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        deg_path = self.files[idx % len(self.files)]
        if self.cache:
            degraded, clean = self._cache[deg_path]
        else:
            degraded = self._load(deg_path)
            clean = self._load(_clean_path(deg_path, self.clean_dir))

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
