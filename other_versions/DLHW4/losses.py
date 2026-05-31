"""Loss functions for image restoration training.

The objective combines a robust pixel-space loss (Charbonnier) with a
Fourier-domain loss. PSNR is governed by pixel error, so Charbonnier is
the dominant term; the frequency term additionally penalizes residual
rain streaks and snow particles, which leave characteristic
high-frequency signatures that are easy to miss in pixel space alone.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """Robust L1 loss, smooth and differentiable near zero."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps2))


class FFTLoss(nn.Module):
    """L1 loss between the 2D Fourier spectra of the prediction and target."""

    def forward(self, pred, target):
        pred_f = torch.fft.rfft2(pred, norm='ortho')
        target_f = torch.fft.rfft2(target, norm='ortho')
        real = F.l1_loss(pred_f.real, target_f.real)
        imag = F.l1_loss(pred_f.imag, target_f.imag)
        return real + imag


class RestorationLoss(nn.Module):
    """Charbonnier loss plus a weighted Fourier-domain loss."""

    def __init__(self, fft_weight=0.1):
        super().__init__()
        self.char = CharbonnierLoss()
        self.fft = FFTLoss()
        self.fft_weight = fft_weight

    def forward(self, pred, target):
        return self.char(pred, target) + self.fft_weight * self.fft(pred, target)
