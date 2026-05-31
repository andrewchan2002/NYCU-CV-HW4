# HW4 - All-in-One Image Restoration (Rain & Snow) with PromptIR (v4)

NYCU Visual Recognition using Deep Learning 2026, Homework 4.

This is the **v4** solution. Same rules as v1/v2/v3 (PromptIR only, trained
from scratch, no pretrained weights, no external data); the goal here is
to push val PSNR to **>= 32.3** and CodaBench PSNR to **>= 33.4**.

## What changed from v3

| Area | v3 | v4 |
|------|----|----|
| Model width `dim` | 48 | **64** (~75 M params, +1.7x capacity) |
| Per-GPU batch (phase 1 / 2) | 4 / 2 | **2 / 1** (memory budget for dim=64) |
| `repeat` | 4 | **2** (keeps total iters/epoch comparable) |
| Loss structural term | 0.05·(1-SSIM) single-scale | **0.05·(1-MS-SSIM)** 3-scale |
| Best-checkpoint saving | single `best.pth` | **top-K (default K=3)** `best1..best3.pth` |
| Inference default | single `best.pth` | **auto-ensemble `best*.pth`** (4-way with `last.pth`) |
| Phase split, total epochs, schedule, EMA, AMP, DDP, TTA, balanced split | kept | kept |

### Why these help (+0.3 dB val / +0.46 dB CodaBench needed)

- **`dim` 48 -> 64.** v3's training curve plateaued near the end - the
  loss kept inching down but val PSNR stopped moving. That's a capacity
  ceiling. 1.7x more channels gives the channel-attention transformer
  blocks more representational room without changing the proven recipe.
- **MS-SSIM** averages SSIM at 3 scales (1x, 0.5x, 0.25x). It captures
  texture/structure quality at multiple frequencies, which complements
  Charbonnier's pixel-wise signal better than single-scale SSIM.
- **Top-K + ensemble.** Saving the K best snapshots and averaging their
  predictions exploits the fact that snapshots from different epochs
  often make uncorrelated errors. Combined with the existing 8-way TTA
  this is a near-free PSNR boost.
- **Same total iters/epoch as v3.** Halving batch and `repeat` together
  keeps the gradient-step count roughly constant, so wall-time per epoch
  is dominated by the dim-64 forward/backward (~1.5-2x v3).

Memory verified on 24 GB GPUs:

| | patch | batch | peak |
|-|-------|-------|------|
| phase 1 | 192 | 2 | **13.2 GB** |
| phase 2 | 256 | 1 | **12.2 GB** |
| (probe) phase 1 | 192 | 3 | 20.2 GB |
| (probe) phase 2 | 256 | 2 | OOM |

If you have >=32 GB GPUs you can bump `--batch_size 3` to speed up phase 1.

## Files

| File | v4 status |
|------|-----------|
| `model.py` | default `dim=48 -> 64`; everything else unchanged |
| `losses.py` | new `MSSSIMLoss`; `RestorationLoss` gains `ms_ssim_weight` |
| `train.py` | new `TopKCheckpoints`; defaults match the v4 recipe |
| `inference.py` | auto-discovers `best*.pth` for ensembling |
| `dataset.py`, `metrics.py`, `requirements.txt` | unchanged from v3 |

## Environment Setup

```bash
conda create -n hw4 python=3.10 -y
conda activate hw4
pip install -r requirements.txt
```

Dataset stays in the v1 folder; scripts default to
`../DLHW4/hw4_realse_dataset`.

## Usage

Run all commands from inside `DLHW4v4/`.

### Training - multi-GPU (recommended)

`batch_size` / `phase2_batch_size` are **per GPU**. Pick free GPUs and
a free port:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29501 \
    train.py --data_root ../DLHW4/hw4_realse_dataset
```

The script auto-switches from 192/2 to 256/1 at epoch 111. Training
saves `last.pth` (resumable) every epoch plus `best1.pth`..`best3.pth`
(top-3 by val PSNR for ensembling).

OOM in phase 2? Set `--phase2_batch_size 1` (already default) or
`--phase2_patch_size 224`. To skip phase 2 entirely:
`--phase1_epochs 150 --epochs 150`.

### Training - single GPU

```bash
python train.py --data_root ../DLHW4/hw4_realse_dataset
```

### Inference (recommended for the final submission)

```bash
# Zero-arg: auto-ensembles checkpoints/best*.pth with 8-way TTA each
python inference.py

# Add the EMA from last.pth for a 4-way ensemble
python inference.py \
    --ckpts checkpoints/best1.pth checkpoints/best2.pth \
            checkpoints/best3.pth checkpoints/last.pth --use_ema
```

Auto-verifies `pred.npz` (keys `0.png`..`99.png`, shape `(3,H,W)`, uint8).

### Create the CodaBench zip

```bash
zip submission.zip pred.npz
```

## Default hyper-parameters

| Item | Phase 1 | Phase 2 |
|------|---------|---------|
| epochs (cumulative) | 0..110 | 110..150 |
| patch size | 192 | 256 (full image) |
| per-GPU batch size | 2 | 1 |
| repeat (crops/image/epoch) | 2 | 2 |
| optimizer | AdamW, lr 2e-4 -> 1e-6, wd 1e-4 | (cosine continues) |
| schedule | 5-epoch warmup + cosine over 150 epochs | (continues) |
| loss | Char + 0.1·FFT + 0.05·Edge + 0.05·MS-SSIM | (same) |
| EMA decay | 0.999 | (same) |
| Top-K saved | best1..best3 by max(val, EMA) PSNR | (same) |

| Model | value |
|-------|-------|
| `dim` | 64 |
| `num_blocks` | (4, 6, 6, 8) |
| `num_refinement_blocks` | 8 |
| `heads` | (1, 2, 4, 8) |
| `prompt_len` | 8 |
| trainable params | ~75 M |

## Performance Target

| | val PSNR | CodaBench PSNR |
|-|----------|----------------|
| v1 baseline | ~29.9 | ~30.9 |
| v2 | 31.59 | ~32.63 |
| v3 | 31.98 | ~32.94 |
| **v4 ** | 31.81| 32.67 |

## References

1. V. Potlapalli, S. W. Zamir, S. Khan, F. S. Khan. *PromptIR: Prompting
   for All-in-One Blind Image Restoration.* NeurIPS 2023.
2. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang.
   *Restormer: Efficient Transformer for High-Resolution Image
   Restoration.* CVPR 2022.
3. Z. Wang, E. P. Simoncelli, A. C. Bovik. *Multiscale Structural
   Similarity for Image Quality Assessment.* Asilomar 2003.
