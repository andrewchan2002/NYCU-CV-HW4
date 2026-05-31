"""Loss functions for image restoration training (v4).

Terms (all computed from scratch -- no pretrained network used):

* **Charbonnier** - robust L1 pixel loss. Dominant, PSNR-aligned.
* **FFT** - L1 in the Fourier domain. Catches the high-frequency residue
  rain streaks and snow particles leave behind.
* **Edge / Sobel-gradient L1** - penalizes blurred / soft edges.
* **SSIM** (optional) - single-scale structural similarity.
* **MS-SSIM (new in v4)** - 3-level multi-scale SSIM; cheap structural
  signal that is closer to how PSNR-on-images is perceived than
  single-scale SSIM, and works better on the 192/256 patches used here.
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


class EdgeLoss(nn.Module):
    """L1 loss on Sobel image gradients, penalizing blurred / soft edges."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0],
                                [-2.0, 0.0, 2.0],
                                [-1.0, 0.0, 1.0]])
        self.register_buffer('kx', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('ky', sobel_x.t().contiguous().view(1, 1, 3, 3))

    def _gradients(self, x):
        b, c, h, w = x.shape
        x = x.reshape(b * c, 1, h, w)
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return gx, gy

    def forward(self, pred, target):
        pgx, pgy = self._gradients(pred)
        tgx, tgy = self._gradients(target)
        return F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)


def _gaussian_window(window_size, sigma, channels):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


class SSIMLoss(nn.Module):
    """``1 - SSIM`` computed with a Gaussian window."""

    def __init__(self, window_size=11, sigma=1.5, channels=3):
        super().__init__()
        self.window_size = window_size
        self.register_buffer('window', _gaussian_window(window_size, sigma, channels))

    def _ssim(self, pred, target):
        c = pred.shape[1]
        pad = self.window_size // 2
        mu1 = F.conv2d(pred, self.window, padding=pad, groups=c)
        mu2 = F.conv2d(target, self.window, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = F.conv2d(pred * pred, self.window, padding=pad, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(target * target, self.window, padding=pad, groups=c) - mu2_sq
        sigma12 = F.conv2d(pred * target, self.window, padding=pad, groups=c) - mu12
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / \
                   ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        return ssim_map.mean()

    def forward(self, pred, target):
        return 1.0 - self._ssim(pred, target)


class MSSSIMLoss(nn.Module):
    """``1 - MS-SSIM`` (3-level multi-scale SSIM).

    SSIM is evaluated at the input resolution and at two 2x-downsampled
    scales (via average pooling), then weighted-averaged. With a 11x11
    window this remains valid down to ~24 px, so both the 192 patches in
    phase 1 and the 256 patches in phase 2 work cleanly.
    """

    def __init__(self, window_size=11, sigma=1.5, channels=3,
                 weights=(0.5, 0.3, 0.2)):
        super().__init__()
        self.ssim = SSIMLoss(window_size, sigma, channels)
        self.weights = weights

    def forward(self, pred, target):
        loss = 0.0
        x, y = pred, target
        for i, w in enumerate(self.weights):
            loss = loss + w * (1.0 - self.ssim._ssim(x, y))
            if i < len(self.weights) - 1:
                x = F.avg_pool2d(x, 2)
                y = F.avg_pool2d(y, 2)
        return loss / sum(self.weights)


class RestorationLoss(nn.Module):
    """Charbonnier + FFT + Edge (+ optional SSIM and MS-SSIM)."""

    def __init__(self, fft_weight=0.1, edge_weight=0.05,
                 ssim_weight=0.0, ms_ssim_weight=0.0):
        super().__init__()
        self.char = CharbonnierLoss()
        self.fft = FFTLoss()
        self.edge = EdgeLoss()
        self.fft_weight = fft_weight
        self.edge_weight = edge_weight
        self.ssim_weight = ssim_weight
        self.ms_ssim_weight = ms_ssim_weight
        self.ssim = SSIMLoss() if ssim_weight > 0 else None
        self.ms_ssim = MSSSIMLoss() if ms_ssim_weight > 0 else None

    def forward(self, pred, target):
        loss = self.char(pred, target)
        if self.fft_weight:
            loss = loss + self.fft_weight * self.fft(pred, target)
        if self.edge_weight:
            loss = loss + self.edge_weight * self.edge(pred, target)
        if self.ssim is not None:
            loss = loss + self.ssim_weight * self.ssim(pred, target)
        if self.ms_ssim is not None:
            loss = loss + self.ms_ssim_weight * self.ms_ssim(pred, target)
        return loss
