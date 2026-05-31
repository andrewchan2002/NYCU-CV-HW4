# HW4 - All-in-One Image Restoration (Rain & Snow) with PromptIR (v2)

NYCU Visual Recognition using Deep Learning 2026, Homework 4.

This is the **improved (v2)** solution. It keeps the PromptIR architecture
and the "train from scratch / provided data only" rules, but rebuilds the
training and inference pipeline to raise the CodaBench PSNR.

## Introduction

The task is blind image restoration: a single model must remove two
degradation types (rain and snow) from `256x256` images, evaluated by
PSNR. **PromptIR** is a Restormer-style transformer U-Net whose decoder is
conditioned by learnable *prompt* modules, so one set of weights adapts to
both degradations without being told the degradation type at test time.

## What changed from v1

| Area | v1 | v2 |
|------|----|----|
| Train/val split | global shuffle | **degradation-balanced** (equal rain/snow held out) |
| Patch size | 128 | **192** (more context for the transformer) |
| Samples / epoch | 1 crop / image | `repeat` crops / image (default **4**) |
| LR schedule | plain cosine | **linear warmup + cosine** |
| Loss | Charbonnier + 0.1·FFT | + **0.05·edge (Sobel)** loss, optional SSIM |
| Image loading | decode every access | optional **in-RAM cache** |
| Multi-GPU | none | **DDP** via `torchrun` |
| Inference | whole image + 8-way TTA | + optional **tiled inference** with Hann blend |
| Checkpoint | weights only | stores model config; `pred.npz` **auto-verified** |

### Why these help PSNR

- **Larger patches (192)** give channel-attention transformer blocks more
  spatial context per step, and 192 is closer to the 256 test resolution.
- **`repeat` + balanced split** mean more, more-diverse gradient steps and a
  validation signal that tracks *both* degradations equally - so the best
  checkpoint is genuinely the best, not biased toward one type.
- **Warmup** stabilizes the first epochs of a from-scratch transformer;
  **cosine** then anneals cleanly to a low LR for a sharp final solution.
- **Edge loss** penalizes the over-smoothing that pixel loss alone allows -
  recovering crisp edges directly raises PSNR.
- **EMA + 8-way TTA** (already in v1) are kept; tiled inference keeps the
  pipeline robust for any image size.

## Method

### Model (`model.py`) - unchanged

4-level transformer U-Net (MDTA channel attention + GDFN), `PixelShuffle`
re-sampling, prompt modules in the decoder, global residual prediction.

### Data (`dataset.py`)

Balanced split, random `192x192` crops, flips + 90-degree rotations,
`[0,1]` normalization, `repeat` factor, optional RAM cache.

### Loss (`losses.py`)

`Charbonnier + 0.1·FFT + 0.05·Edge` (+ optional SSIM). All terms are
computed from scratch - no pretrained network is used.

## Environment Setup

```bash
conda create -n hw4 python=3.10 -y
conda activate hw4
pip install -r requirements.txt
```

The dataset stays in the v1 folder; scripts default to
`../DLHW4/hw4_realse_dataset`:

```
hw4_realse_dataset/
  train/degraded/{rain,snow}-*.png
  train/clean/{rain,snow}_clean-*.png
  test/degraded/{0..99}.png
```

## Usage

Run all commands from inside `DLHW4v2/`.

### Training - single GPU

```bash
python train.py --data_root ../DLHW4/hw4_realse_dataset
```

### Training - multi-GPU (DDP)

`batch_size` is **per GPU**; effective batch = `batch_size * NUM_GPUS`.

```bash
# use 4 GPUs
torchrun --nproc_per_node=4 train.py --data_root ../DLHW4/hw4_realse_dataset

# pick specific GPUs (e.g. GPU 0 and 1)
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py \
    --data_root ../DLHW4/hw4_realse_dataset
```

Best checkpoint -> `checkpoints/best.pth`; resume with
`--resume checkpoints/last.pth`. If you hit out-of-memory, lower
`--patch_size` (e.g. 160) or `--batch_size`, or pass `--no_cache`.

### Inference (generate the submission file)

```bash
python inference.py --ckpt checkpoints/best.pth --output pred.npz
```

Writes `pred.npz` (keys `0.png`..`99.png`, values `uint8` `(3,H,W)`, RGB)
and verifies it automatically. Tiled inference: add `--tile 256`.

### Create the CodaBench zip

```bash
zip submission.zip pred.npz
```

Upload `submission.zip` (it must contain a file named exactly `pred.npz`).

## Key hyper-parameters (defaults)

| Item | Value |
|------|-------|
| base dim / blocks / heads | 48 / (4,6,6,8) / (1,2,4,8) |
| patch size | 192 |
| batch size (per GPU) | 4 |
| repeat (crops/image/epoch) | 4 |
| optimizer | AdamW, lr 2e-4, wd 1e-4 |
| schedule | 4-epoch warmup + cosine, 120 epochs, min lr 1e-6 |
| loss | Charbonnier + 0.1·FFT + 0.05·Edge |
| EMA decay | 0.999 |

## Performance Target

Baseline (v1): val PSNR ~29.9, CodaBench ~30.9 dB.
Target: CodaBench PSNR >= 32.35 dB.

_Insert your CodaBench leaderboard screenshot here after submission._

## References

1. V. Potlapalli, S. W. Zamir, S. Khan, F. S. Khan. *PromptIR: Prompting
   for All-in-One Blind Image Restoration.* NeurIPS 2023.
2. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang.
   *Restormer: Efficient Transformer for High-Resolution Image
   Restoration.* CVPR 2022.
