# HW4 - All-in-One Image Restoration (Rain & Snow Removal)

**NYCU Visual Recognition using Deep Learning 2026 — Homework 4**

Student ID: 314553001
Name: 曾敬堯
---

## Task

Blind all-in-one image restoration: a **single model** must remove both rain and snow degradation from 256×256 images, evaluated by PSNR on [CodaBench](https://www.codabench.org/). The model does not see a degradation-type label at test time.

---

## Best Submission — v3 (`DLHW4v3/`)

The submitted version is **v3**, which achieves the highest CodaBench PSNR.

| Version | Val PSNR | CodaBench PSNR |
|---------|----------|----------------|
| v1 (baseline) | 29.9 | ~30.9 |
| v2 | 31.59 | 32.63 |
| v3 **(submitted)** | 31.98 | **~32.94** |
| v4 | 31.81 | ~32.67 |

---

## Method Overview (v3)

The model is **PromptIR** (Potlapalli et al., NeurIPS 2023) implemented from scratch — no pretrained weights, no external data.

### Architecture (`DLHW4v3/model.py`)

A 4-level Restormer-style transformer U-Net with:
- **MDTA** — Multi-Dconv head transposed (channel) self-attention; linear cost in pixels.
- **GDFN** — Gated-Dconv feed-forward network.
- **PromptGenBlock / PromptBlock** — input-conditioned prompt modules in the decoder that adapt one set of weights to different degradation types.
- **Global residual** — the network predicts the clean residual added back to the noisy input.

Model capacity (v3): `dim=48`, `num_refinement_blocks=8`, `prompt_len=8` → **~43.6 M parameters**.

### Training (`DLHW4v3/train.py`)

**Two-phase progressive training** is the key improvement over v2:

| | Phase 1 | Phase 2 |
|-|---------|---------|
| Epochs | 0 – 110 | 110 – 150 |
| Patch size | 192 × 192 | **256 × 256** (test resolution) |
| Per-GPU batch | 4 | 2 |

Additional training details:
- **Balanced train/val split** — equal rain/snow samples held out.
- **EMA** (decay 0.999) of model weights; best of raw/EMA is checkpointed.
- **AMP** mixed-precision + gradient clipping.
- **DDP** multi-GPU support via `torchrun`.
- 5-epoch warmup + cosine LR schedule (AdamW, lr 2e-4 → 1e-6, wd 1e-4).

### Loss (`DLHW4v3/losses.py`)

```
L = Charbonnier + 0.1·FFT + 0.05·Edge (Sobel) + 0.05·(1 − SSIM)
```

### Inference (`DLHW4v3/inference.py`)

- **8-way geometric TTA** (flips + 90° rotations), predictions averaged.
- **Multi-checkpoint ensemble**: averages predictions from `best.pth` and the EMA stored in `last.pth`.

---

## Quick Start (v3)

### 1 — Environment

```bash
conda create -n hw4 python=3.10 -y
conda activate hw4
pip install -r requirements.txt
```

### 2 — Dataset layout

```
hw4_realse_dataset/
  train/
    degraded/   rain-*.png  snow-*.png
    clean/      rain_clean-*.png  snow_clean-*.png
  test/
    degraded/   0.png … 99.png
```

Place the dataset at `../hw4_realse_dataset/` relative to `DLHW4v3/`, or pass `--data_root <path>`.

### 3 — Training

Single GPU:
```bash
cd DLHW4v3
python train.py --data_root ../hw4_realse_dataset
```

Multi-GPU (DDP):
```bash
cd DLHW4v3
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py \
    --data_root ../hw4_realse_dataset
```

Checkpoints are written to `DLHW4v3/checkpoints/` (`best.pth`, `last.pth`).

### 4 — Inference

```bash
cd DLHW4v3
# Recommended: ensemble best.pth + EMA from last.pth
python inference.py \
    --ckpts checkpoints/best.pth checkpoints/last.pth \
    --use_ema --output pred.npz
```

### 5 — Submission

```bash
zip submission.zip pred.npz   # upload submission.zip to CodaBench
```

---

## Repository Layout

```
newhw4/
├── README.md               ← this file
├── requirements.txt        ← shared dependencies
├── DLHW4v3/                ← BEST VERSION (submitted)
│   ├── model.py
│   ├── dataset.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── inference.py
│   └── README.md           ← v3-specific notes
└── other_versions/
    ├── DLHW4/              ← v1: baseline PromptIR
    ├── DLHW4v2/            ← v2: balanced split, 192px, DDP
    └── DLHW4v4/            ← v4: wider model (dim=64, ~75M params)
```

Each sub-version folder contains its own `README.md` documenting what changed and why.

---
## CodaBench Result

![CodaBench Result](conda.png)

---

## References

1. V. Potlapalli, S. W. Zamir, S. Khan, F. S. Khan. *PromptIR: Prompting for All-in-One Blind Image Restoration.* NeurIPS 2023.
2. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang. *Restormer: Efficient Transformer for High-Resolution Image Restoration.* CVPR 2022.
