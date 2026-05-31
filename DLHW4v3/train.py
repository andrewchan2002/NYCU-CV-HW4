"""Training script for the PromptIR rain/snow restoration model (v3).

Single-GPU:
    python train.py --data_root ../DLHW4/hw4_realse_dataset

Multi-GPU (DDP via torchrun):
    torchrun --nproc_per_node=NUM_GPUS train.py --data_root ../DLHW4/hw4_realse_dataset

`batch_size` is per-GPU; the effective batch is batch_size * NUM_GPUS.
To pick specific GPUs use CUDA_VISIBLE_DEVICES, e.g.:
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py ...

Improvements over v2
--------------------
* **Two-phase progressive training**
  - Phase 1 (epochs 0..phase1_epochs): random `192x192` crops, batch_size.
  - Phase 2 (phase1_epochs..epochs): full `256x256` (= test resolution)
    with a smaller per-GPU batch, so the network is fine-tuned at the
    exact resolution it is evaluated on.
* **More model capacity** (kept inside PromptIR):
  - `num_refinement_blocks` 4 -> 8 (more high-resolution refinement).
  - `prompt_len` 5 -> 8 (richer learned prompt bank).
* **SSIM term enabled** in the loss (structural similarity, small weight),
  on top of Charbonnier + FFT + Edge.
* Inference can now ensemble multiple checkpoints (see `inference.py`).
"""
import argparse
import copy
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from dataset import RainSnowDataset, split_train_val
from losses import RestorationLoss
from metrics import psnr
from model import PromptIR


class EMA:
    """Maintains an exponential moving average of a model's parameters."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s_param, param in zip(self.shadow.parameters(), model.parameters()):
            s_param.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
        for s_buf, buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.copy_(buf)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(epoch, warmup, total, min_ratio):
    """LR multiplier: linear warmup then cosine decay down to ``min_ratio``."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total - warmup)
    progress = min(1.0, progress)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device):
    """Computes the average PSNR of ``model`` over a validation loader."""
    model.eval()
    total, count = 0.0, 0
    use_amp = device.type == 'cuda'
    for degraded, clean in loader:
        degraded, clean = degraded.to(device), clean.to(device)
        with torch.autocast('cuda', enabled=use_amp):
            restored = model(degraded)
        restored = restored.float().clamp(0.0, 1.0)
        total += psnr(restored, clean) * degraded.size(0)
        count += degraded.size(0)
    return total / max(count, 1)


def make_loader(train_set, batch_size, num_workers, sampler, distributed):
    """Builds a DataLoader, using the given ``sampler`` under DDP and
    ``shuffle=True`` otherwise."""
    if distributed:
        return DataLoader(train_set, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    return DataLoader(train_set, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True, drop_last=True)


def parse_args():
    parser = argparse.ArgumentParser(description='Train PromptIR (v3) for rain/snow restoration.')
    parser.add_argument('--data_root', default='../DLHW4/hw4_realse_dataset')
    parser.add_argument('--epochs', type=int, default=150,
                        help='Total epochs (phase1 + phase2).')
    parser.add_argument('--phase1_epochs', type=int, default=110,
                        help='Number of epochs trained at the phase-1 patch size.')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Per-GPU batch size for phase 1.')
    parser.add_argument('--patch_size', type=int, default=192,
                        help='Phase-1 random-crop size.')
    parser.add_argument('--phase2_batch_size', type=int, default=2,
                        help='Per-GPU batch size for phase 2 (full-image fine-tune).')
    parser.add_argument('--phase2_patch_size', type=int, default=256,
                        help='Phase-2 crop size; 256 = full training image = test resolution.')
    parser.add_argument('--repeat', type=int, default=4,
                        help='Random crops drawn per image per epoch.')
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--fft_weight', type=float, default=0.1)
    parser.add_argument('--edge_weight', type=float, default=0.05)
    parser.add_argument('--ssim_weight', type=float, default=0.05)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--dim', type=int, default=48)
    parser.add_argument('--num_refinement_blocks', type=int, default=8)
    parser.add_argument('--prompt_len', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=6)
    parser.add_argument('--val_size', type=int, default=100)
    parser.add_argument('--no_cache', action='store_true')
    parser.add_argument('--ckpt_dir', default='checkpoints')
    parser.add_argument('--resume', default='')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    # Distributed setup
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    is_distributed = world_size > 1

    if is_distributed:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)

    is_main = (local_rank == 0)

    set_seed(args.seed + local_rank)
    torch.backends.cudnn.benchmark = True

    device = torch.device('cuda', local_rank) if torch.cuda.is_available() else torch.device('cpu')
    if is_main:
        print(f'Using device: {device} | world_size: {world_size}')
        os.makedirs(args.ckpt_dir, exist_ok=True)

    # Dataset (degradation-balanced split)
    degraded_dir = os.path.join(args.data_root, 'train', 'degraded')
    clean_dir = os.path.join(args.data_root, 'train', 'clean')

    train_files, val_files = split_train_val(degraded_dir, args.val_size, args.seed)
    if is_main:
        print(f'Train pairs: {len(train_files)} | Validation pairs: {len(val_files)} '
              f'(balanced rain/snow)')

    cache = not args.no_cache
    train_set = RainSnowDataset(degraded_dir, clean_dir, args.patch_size,
                                train=True, files=train_files,
                                repeat=args.repeat, cache=cache)
    val_set = RainSnowDataset(degraded_dir, clean_dir, train=False,
                              files=val_files, cache=cache)

    if is_distributed:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size,
                                           rank=local_rank, shuffle=True)
    else:
        train_sampler = None
    train_loader = make_loader(train_set, args.batch_size, args.num_workers,
                               train_sampler, is_distributed)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # Model, EMA, optimizer, scheduler
    model_kwargs = {'dim': args.dim,
                    'num_refinement_blocks': args.num_refinement_blocks,
                    'prompt_len': args.prompt_len}
    model = PromptIR(**model_kwargs).to(device)
    if is_main:
        n_params = sum(p.numel() for p in model.parameters())
        print(f'Model parameters: {n_params / 1e6:.2f} M | kwargs={model_kwargs}')

    ema = EMA(model, decay=args.ema_decay)

    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    raw_model = model.module if is_distributed else model

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    min_ratio = args.min_lr / args.lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda epoch: warmup_cosine(epoch, args.warmup_epochs, args.epochs, min_ratio),
    )
    criterion = RestorationLoss(fft_weight=args.fft_weight,
                                edge_weight=args.edge_weight,
                                ssim_weight=args.ssim_weight).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    # Resume
    start_epoch, best_psnr = 0, 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        raw_model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        ema.shadow.load_state_dict(ckpt['ema'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr = ckpt.get('best_psnr', 0.0)
        if is_main:
            print(f'Resumed from {args.resume}: starting at epoch {start_epoch}')

    # Training loop with phase switch
    use_amp = device.type == 'cuda'
    current_phase = 0
    for epoch in range(start_epoch, args.epochs):
        # Switch to phase 2 when we cross the phase1 boundary.
        target_phase = 2 if epoch >= args.phase1_epochs else 1
        if target_phase != current_phase:
            current_phase = target_phase
            if target_phase == 2:
                train_set.patch_size = args.phase2_patch_size
                new_batch = args.phase2_batch_size
            else:
                train_set.patch_size = args.patch_size
                new_batch = args.batch_size
            train_loader = make_loader(train_set, new_batch, args.num_workers,
                                       train_sampler, is_distributed)
            if is_main:
                print(f'>>> Phase {target_phase}: '
                      f'patch_size={train_set.patch_size} '
                      f'per-GPU batch_size={new_batch}')

        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_start = time.time()
        running_loss = 0.0

        for i, (degraded, clean) in enumerate(train_loader):
            degraded, clean = degraded.to(device), clean.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast('cuda', enabled=use_amp):
                restored = model(degraded)
            loss = criterion(restored.float(), clean)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(raw_model)

            running_loss += loss.item()
            if is_main and (i + 1) % 200 == 0:
                print(f'  epoch {epoch + 1} | iter {i + 1}/{len(train_loader)} '
                      f'| loss {running_loss / (i + 1):.4f}')

        scheduler.step()

        # Validation and checkpointing (rank 0 only)
        if is_main:
            val_psnr = evaluate(raw_model, val_loader, device)
            ema_psnr = evaluate(ema.shadow, val_loader, device)
            print(f'[epoch {epoch + 1}/{args.epochs}] '
                  f'phase {current_phase} | '
                  f'loss {running_loss / len(train_loader):.4f} '
                  f'| val PSNR {val_psnr:.2f} | EMA PSNR {ema_psnr:.2f} '
                  f'| lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - epoch_start:.0f}s')

            torch.save({
                'epoch': epoch,
                'model': raw_model.state_dict(),
                'ema': ema.shadow.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'model_kwargs': model_kwargs,
            }, os.path.join(args.ckpt_dir, 'last.pth'))

            best_state = ema.shadow if ema_psnr >= val_psnr else raw_model
            current_psnr = max(val_psnr, ema_psnr)
            if current_psnr > best_psnr:
                best_psnr = current_psnr
                torch.save({'model': best_state.state_dict(), 'psnr': best_psnr,
                            'model_kwargs': model_kwargs},
                           os.path.join(args.ckpt_dir, 'best.pth'))
                print(f'  -> new best PSNR {best_psnr:.2f} dB, saved best.pth')

        if is_distributed:
            dist.barrier()

    if is_main:
        print(f'Training complete. Best validation PSNR: {best_psnr:.2f} dB')

    if is_distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
