# HW4 - All-in-One Image Restoration (Rain & Snow) with PromptIR

NYCU Visual Recognition using Deep Learning 2026, Homework 4.

## Introduction

The task is blind image restoration: a single model must remove two
degradation types (rain and snow) from `256x256` images, evaluated by
PSNR. This repository implements **PromptIR** from scratch (no pretrained
weights, no external data) - a Restormer-style transformer U-Net whose
decoder is conditioned by learnable *prompt* modules. The prompts let one
set of weights adapt to different degradations without being told the
degradation type at test time.

## Method

### Model architecture (`model.py`)

- **Backbone:** a 4-level transformer U-Net. Each level stacks several
  `TransformerBlock`s, each combining
  - **MDTA** - Multi-Dconv head transposed self-attention. Attention is
    computed across channels (with a learnable per-head temperature),
    giving linear cost in the number of pixels.
  - **GDFN** - a gated-Dconv feed-forward network.
- **Down/Up-sampling:** `PixelUnshuffle` / `PixelShuffle` paired with a
  conv, so resolution and channel count change losslessly.
- **Prompt modules:** at each decoder stage a `PromptGenBlock` predicts
  input-conditioned weights over a learnable prompt bank, builds a spatial
  prompt, and a `PromptBlock` fuses it with the decoder features through a
  transformer block.
- **Global residual:** the network predicts the clean residual that is
  added back to the input image.

### Data pre-processing (`dataset.py`)

- Random `128x128` crops from the `256x256` training images.
- Geometric augmentation: horizontal/vertical flips and 90-degree rotations.
- Pixel values normalized to `[0, 1]`.

### Loss (`losses.py`)

`RestorationLoss = Charbonnier + 0.1 * FFT`. Charbonnier (robust L1) is the
dominant, PSNR-aligned term; the Fourier-domain L1 additionally suppresses
residual high-frequency rain/snow artifacts.

### Training tricks

- AdamW + cosine-annealing learning rate.
- Mixed-precision (AMP) training with gradient clipping.
- **EMA** of model weights; the better of raw / EMA weights is checkpointed.
- **Test-time augmentation:** 8-way geometric self-ensemble at inference.

### Hyper-parameters (defaults)

| Item | Value |
|------|-------|
| base dim / blocks / heads | 48 / (4,6,6,8) / (1,2,4,8) |
| patch size | 128 |
| batch size | 4 |
| optimizer | AdamW, lr 2e-4, wd 1e-4 |
| schedule | cosine, 200 epochs, eta_min 1e-6 |
| EMA decay | 0.999 |

## Environment Setup

```bash
conda create -n hw4 python=3.10 -y
conda activate hw4
pip install -r requirements.txt
```

Expected dataset layout:

```
hw4_realse_dataset/
  train/degraded/{rain,snow}-*.png
  train/clean/{rain,snow}_clean-*.png
  test/degraded/{0..99}.png
```

## Usage

### Training

```bash
python train.py --data_root hw4_realse_dataset --epochs 200 --batch_size 4
```

The best checkpoint is written to `checkpoints/best.pth`; resume with
`--resume checkpoints/last.pth`.

### Inference (generate the submission file)

```bash
python inference.py --ckpt checkpoints/best.pth --output pred.npz
```

This writes `pred.npz` (keys `0.png`..`99.png`, values `uint8` `(3,H,W)`).
Zip `pred.npz` and upload it to CodaBench.

## Performance Snapshot

Target: PSNR > 32 dB (strong baseline ~30 dB).

_Insert your CodaBench leaderboard screenshot here after submission._

## References

1. V. Potlapalli, S. W. Zamir, S. Khan, F. S. Khan. *PromptIR: Prompting
   for All-in-One Blind Image Restoration.* NeurIPS 2023.
2. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang.
   *Restormer: Efficient Transformer for High-Resolution Image
   Restoration.* CVPR 2022.
