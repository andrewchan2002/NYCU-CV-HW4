# HW4 - All-in-One Image Restoration (Rain & Snow) with PromptIR (v3)

NYCU Visual Recognition using Deep Learning 2026, Homework 4.

This is the **v3** solution. It keeps the same rules as v1/v2 (PromptIR
only, trained from scratch, no pretrained weights, no external data) and
builds on v2 to push CodaBench PSNR from ~32.2 dB toward the **>=33.8 dB**
target.

## What changed from v2

| Area | v2 | v3 |
|------|----|----|
| Training schedule | single phase, 120 epochs at 192 | **two-phase progressive**: 110 epochs at 192, then 40 at 256 |
| Phase-2 batch | n/a | per-GPU batch 2 (full-image fine-tune at test resolution) |
| Model capacity | dim 48, refine 4, prompts 5 | dim 48, **refine 8**, **prompts 8** (~43.6 M params) |
| Loss | Char + 0.1·FFT + 0.05·Edge | + **0.05·(1 - SSIM)** |
| Inference | single checkpoint | **multi-checkpoint ensemble** (`--ckpts` + `--use_ema`) |
| Everything else | EMA, AMP, balanced split, 8-way TTA, DDP | kept |

### Why these help (toward +1.6 dB)

- **Phase-2 fine-tune at 256x256** matches the training distribution to the
  test resolution exactly. After phase-1 has built a strong general model
  at 192, phase-2 sharpens it where it will be evaluated.
- **More refinement blocks** double the high-resolution post-processing
  capacity (cheap in params, focused on the final image).
- **Longer prompt bank** lets the prompt module mix more degradation-aware
  components, giving snow and rain branches more "room" in one model.
- **SSIM** adds a structural signal alongside Charbonnier so edges and
  textures are reconstructed more faithfully.
- **Checkpoint ensembling** averages predictions from the best snapshot
  and the EMA at the end of training; small, near-free PSNR gain on top
  of the existing 8-way TTA.

Memory verified on 24 GB GPUs: phase-1 ~19.4 GB, phase-2 ~17.2 GB.

## Files

| File | v3 status |
|------|-----------|
| `model.py` | defaults bumped: `num_refinement_blocks=8`, `prompt_len=8` |
| `train.py` | two-phase progressive training, SSIM in loss |
| `inference.py` | multi-checkpoint ensemble (`--ckpts`, `--use_ema`) |
| `dataset.py`, `losses.py`, `metrics.py`, `requirements.txt` | unchanged from v2 |

## Environment Setup

```bash
conda create -n hw4 python=3.10 -y
conda activate hw4
pip install -r requirements.txt
```

The dataset stays in the v1 folder; scripts default to
`../DLHW4/hw4_realse_dataset`.

## Usage

Run all commands from inside `DLHW4v3/`.

### Training - single GPU

```bash
python train.py --data_root ../DLHW4/hw4_realse_dataset
```

### Training - multi-GPU (DDP)

`batch_size`/`phase2_batch_size` are **per GPU**.

```bash
# 4 GPUs
torchrun --nproc_per_node=4 train.py --data_root ../DLHW4/hw4_realse_dataset

# pick specific GPUs, custom port (e.g. if 29500 is in use)
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29501 \
    train.py --data_root ../DLHW4/hw4_realse_dataset
```

If you hit OOM in phase 2, drop `--phase2_batch_size 1` or
`--phase2_patch_size 224`. To skip phase 2 entirely set
`--phase1_epochs` equal to `--epochs`.

### Inference - single checkpoint (same as v2)

```bash
python inference.py --ckpts checkpoints/best.pth --output pred.npz
```

### Inference - checkpoint ensemble (recommended for the final submission)

```bash
python inference.py \
    --ckpts checkpoints/best.pth checkpoints/last.pth \
    --use_ema --output pred.npz
```

This averages predictions from `best.pth` and the EMA stored in
`last.pth`, each run with 8-way geometric TTA. Auto-verifies the
`pred.npz` (keys, shape, dtype).

### Create the CodaBench zip

```bash
zip submission.zip pred.npz
```

## Default hyper-parameters

| Item | Phase 1 | Phase 2 |
|------|---------|---------|
| epochs (cumulative) | 0..110 | 110..150 |
| patch size | 192 | 256 (full image) |
| per-GPU batch size | 4 | 2 |
| repeat (crops/image/epoch) | 4 | 4 |
| optimizer | AdamW, lr 2e-4 -> 1e-6, wd 1e-4 | (cosine continues) |
| schedule | 5-epoch warmup + cosine over 150 epochs | (continues) |
| loss | Charbonnier + 0.1·FFT + 0.05·Edge + 0.05·(1-SSIM) | (same) |
| EMA decay | 0.999 | (same) |

## Performance Target

| | val PSNR | CodaBench PSNR |
|-|----------|----------------|
| v1 baseline | ~29.9 | ~30.9 |
| v2 | 31.59 | ~32.2 |
| **v3 target** | - | **>= 33.8** |
 
_Insert your CodaBench leaderboard screenshot here after submission._

## References

1. V. Potlapalli, S. W. Zamir, S. Khan, F. S. Khan. *PromptIR: Prompting
   for All-in-One Blind Image Restoration.* NeurIPS 2023.
2. S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang.
   *Restormer: Efficient Transformer for High-Resolution Image
   Restoration.* CVPR 2022.
