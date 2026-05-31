"""Training script for the PromptIR rain/snow restoration model.

Single-GPU:
    python train.py --data_root hw4_realse_dataset --epochs 200 --batch_size 4

Multi-GPU (DDP via torchrun):
    torchrun --nproc_per_node=NUM_GPUS train.py --data_root hw4_realse_dataset --epochs 200 --batch_size 4

batch_size is per-GPU; effective batch = batch_size * NUM_GPUS.
"""
import argparse
import copy
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from dataset import RainSnowDataset, list_degraded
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


def parse_args():
    parser = argparse.ArgumentParser(description='Train PromptIR for rain/snow restoration.')
    parser.add_argument('--data_root', default='hw4_realse_dataset',
                        help='Folder containing train/ and test/ subdirectories.')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Per-GPU batch size.')
    parser.add_argument('--patch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--fft_weight', type=float, default=0.1)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_size', type=int, default=100,
                        help='Number of training pairs held out for validation.')
    parser.add_argument('--ckpt_dir', default='checkpoints')
    parser.add_argument('--resume', default='', help='Path to a last.pth checkpoint.')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------ #
    # Distributed setup                                                    #
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # Dataset                                                              #
    # ------------------------------------------------------------------ #
    degraded_dir = os.path.join(args.data_root, 'train', 'degraded')
    clean_dir = os.path.join(args.data_root, 'train', 'clean')

    files = list_degraded(degraded_dir)
    random.Random(args.seed).shuffle(files)
    val_files = files[:args.val_size]
    train_files = files[args.val_size:]
    if is_main:
        print(f'Train pairs: {len(train_files)} | Validation pairs: {len(val_files)}')

    train_set = RainSnowDataset(degraded_dir, clean_dir, args.patch_size,
                                train=True, files=train_files)
    val_set = RainSnowDataset(degraded_dir, clean_dir, train=False, files=val_files)

    if is_distributed:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size,
                                           rank=local_rank, shuffle=True)
        train_loader = DataLoader(train_set, batch_size=args.batch_size,
                                  sampler=train_sampler,
                                  num_workers=args.num_workers, pin_memory=True,
                                  drop_last=True)
    else:
        train_sampler = None
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True,
                                  drop_last=True)

    # Validation runs only on rank 0
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # ------------------------------------------------------------------ #
    # Model, EMA, optimizer                                                #
    # ------------------------------------------------------------------ #
    model = PromptIR().to(device)
    if is_main:
        n_params = sum(p.numel() for p in model.parameters())
        print(f'Model parameters: {n_params / 1e6:.2f} M')

    # EMA is maintained on the raw (un-wrapped) model on every rank,
    # but only rank 0 uses it for validation and checkpointing.
    ema = EMA(model, decay=args.ema_decay)

    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # raw_model is the un-wrapped PromptIR for optimizer, EMA, and eval
    raw_model = model.module if is_distributed else model

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = RestorationLoss(fft_weight=args.fft_weight).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    # ------------------------------------------------------------------ #
    # Resume                                                               #
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # Training loop                                                        #
    # ------------------------------------------------------------------ #
    use_amp = device.type == 'cuda'
    for epoch in range(start_epoch, args.epochs):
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
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(raw_model)

            running_loss += loss.item()
            if is_main and (i + 1) % 100 == 0:
                print(f'  epoch {epoch + 1} | iter {i + 1}/{len(train_loader)} '
                      f'| loss {running_loss / (i + 1):.4f}')

        scheduler.step()

        # ------------------------------------------------------------------ #
        # Validation and checkpointing (rank 0 only)                         #
        # ------------------------------------------------------------------ #
        if is_main:
            val_psnr = evaluate(raw_model, val_loader, device)
            ema_psnr = evaluate(ema.shadow, val_loader, device)
            print(f'[epoch {epoch + 1}/{args.epochs}] loss {running_loss / len(train_loader):.4f} '
                  f'| val PSNR {val_psnr:.2f} | EMA PSNR {ema_psnr:.2f} '
                  f'| lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - epoch_start:.0f}s')

            torch.save({
                'epoch': epoch,
                'model': raw_model.state_dict(),
                'ema': ema.shadow.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_psnr': best_psnr,
            }, os.path.join(args.ckpt_dir, 'last.pth'))

            best_state = ema.shadow if ema_psnr >= val_psnr else raw_model
            current_psnr = max(val_psnr, ema_psnr)
            if current_psnr > best_psnr:
                best_psnr = current_psnr
                torch.save({'model': best_state.state_dict(), 'psnr': best_psnr},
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
