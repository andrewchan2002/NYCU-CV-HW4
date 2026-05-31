"""Image quality metrics."""
import torch


def psnr(pred, target, max_val=1.0):
    """Mean peak signal-to-noise ratio (dB) over a batch of images.

    Args:
        pred: Restored images, shape ``[B, C, H, W]`` in ``[0, max_val]``.
        target: Ground-truth clean images of the same shape.
        max_val: Maximum possible pixel value.

    Returns:
        The batch-averaged PSNR as a Python float.
    """
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    return torch.mean(20.0 * torch.log10(max_val / torch.sqrt(mse))).item()
