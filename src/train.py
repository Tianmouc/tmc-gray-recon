#!/usr/bin/env python3
"""
TMC-gray-recon: SD → Gray reconstruction training script.

Simplified from TMC-DR: only uses the SD branch, no exposure params, no RGB,
no optical flow, no HDR. Output is a single-channel gray image.
"""

import os
import sys
import yaml
import datetime
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import math
from torchvision.utils import make_grid
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import SDGrayNet
from dataset import SDGrayDataset, collate_fn, upsample_sd, calculate_psnr, calculate_ssim
from loss import GrayReconLoss


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        # Fallback for non-distributed
        rank = 0
        world_size = 1
        local_rank = 0
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"

    if world_size > 1:
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def normalize_tensor(x):
    """Normalize tensor to [0, 1] per sample."""
    b = x.shape[0]
    x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
    x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
    return (x - x_min) / (x_max - x_min + 1e-8)


class WarmupCosineLR:
    def __init__(self, optimizer, warmup_iters, total_iters):
        self.optimizer = optimizer
        self.warmup_iters = warmup_iters
        self.total_iters = total_iters
        self.last_iter = -1

    def step(self):
        self.last_iter += 1
        for pg in self.optimizer.param_groups:
            if self.last_iter < self.warmup_iters:
                lr = pg["initial_lr"] * (self.last_iter + 1) / (self.warmup_iters + 1)
            else:
                progress = (self.last_iter - self.warmup_iters) / max(1, self.total_iters - self.warmup_iters)
                lr = pg["initial_lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, progress))))
            pg["lr"] = lr

    def get_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


def train(config):
    rank, world_size, local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    if rank == 0:
        print(f"Distributed training initialized: {world_size} GPUs")
        print(f"Using device: {device}")

    # Log dir (TensorBoard)
    writer = None
    ckpt_dir = ""
    if rank == 0:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = os.path.join("runs", timestamp)
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)

        # Checkpoints dir (Weights and Configs)
        ckpt_dir = os.path.join("ckpts_tmp", timestamp)
        os.makedirs(ckpt_dir, exist_ok=True)
        config_path = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
        if os.path.exists(config_path):
            shutil.copy(config_path, os.path.join(ckpt_dir, "config.yaml"))

    # Dataset
    split_file = config.get("split_file", None)
    crop_size = config.get("crop_size", None)
    if crop_size:
        crop_size = tuple(crop_size)

    train_dataset = SDGrayDataset(
        root_dir=config["data_root"],
        mode="train",
        split_file=split_file,
        norm_anchor=config.get("norm_anchor", 1.0),
        crop_size=crop_size,
    )
    
    train_sampler = DistributedSampler(train_dataset) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"] // world_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.get("num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_dataset = SDGrayDataset(
        root_dir=config["data_root"],
        mode="test",
        split_file=split_file,
        norm_anchor=config.get("norm_anchor", 1.0),
        crop_size=None,
    )
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if world_size > 1 else None
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("val_batch_size", 4),
        shuffle=False,
        sampler=val_sampler,
        num_workers=config.get("num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Model
    model = SDGrayNet(
        inChannels=2,
        outChannels=1,
        embeddim=config.get("embeddim", 32),
        use_cbam=config.get("use_cbam", True)
    ).to(device)

    # Load pretrained
    pretrained = config.get("pretrained_ckpt", None)
    if pretrained and os.path.exists(pretrained):
        if rank == 0:
            print(f"Loading pretrained: {pretrained}")
        state = torch.load(pretrained, map_location=device, weights_only=False)
        new_state = {k.replace("module.", ""): v for k, v in state.items()}
        model_dict = model.state_dict()
        loaded = {k: v for k, v in new_state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(loaded)
        model.load_state_dict(model_dict)
        if rank == 0:
            print(f"Loaded {len(loaded)}/{len(model_dict)} parameters from checkpoint")

    # DDP wrapper
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config.get("weight_decay", 1e-4))
    for pg in optimizer.param_groups:
        pg["initial_lr"] = pg["lr"]

    accumulation_steps = config.get("grad_accumulation_steps", 1)
    steps_per_epoch = len(train_loader) // accumulation_steps
    total_iters = config["epochs"] * steps_per_epoch
    warmup_iters = min(500, total_iters // 10)
    scheduler = WarmupCosineLR(optimizer, warmup_iters, total_iters)

    # Loss
    criterion = GrayReconLoss(
        l1_weight=config.get("l1_weight", 1.0),
        ssim_weight=config.get("ssim_weight", 0.2),
    )

    use_amp = config.get("use_amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Training Loop
    epochs = config["epochs"]
    best_psnr = 0.0
    global_step = 0

    for epoch in range(epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        
        model.train()
        epoch_loss = 0.0
        
        pbar = None
        if rank == 0:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        else:
            pbar = train_loader

        optimizer.zero_grad()
        for batch_idx, batch in enumerate(pbar):
            if batch is None:
                continue

            sd = batch["sd"].to(device, non_blocking=True)
            gray_gt = batch["gray_gt"].to(device, non_blocking=True)

            # sd shape: [B, 2, 2, 160, 160] (time, channel, H, W)
            sd_single = sd[:, -1, :, :, :]  # [B, 2, 160, 160] use last time step
            sd_input = sd_single.unsqueeze(1)  # [B, 1, 2, 160, 160]
            gt_H, gt_W = gray_gt.shape[2], gray_gt.shape[3]

            sd_up = upsample_sd(sd_input, sensor_height=gt_H, sensor_width=gt_W)  # [B, 1, 2, H, W]
            sd_up = sd_up.squeeze(1)  # [B, 2, H, W]

            # Forward
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_gray = model(sd_up)  # [B, 1, H, W]

                if pred_gray.shape[2:] != gray_gt.shape[2:]:
                    gray_gt = nn.functional.interpolate(gray_gt, size=pred_gray.shape[2:], mode="bilinear", align_corners=False)

                loss = criterion(pred_gray, gray_gt) / accumulation_steps

            if not torch.isfinite(loss):
                if rank == 0:
                    print(f"[WARN] Non-finite loss at step {global_step}, skipping")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            # Training metrics (PSNR/SSIM) - calculate periodically or on rank 0 only for speed
            # To save memory and time, we calculate metrics on rank 0 or for all but only log on rank 0
            with torch.no_grad():
                pred_n = normalize_tensor(pred_gray.float())
                gt_n = normalize_tensor(gray_gt.float())
                batch_psnr = calculate_psnr(pred_n, gt_n)
                batch_ssim = calculate_ssim(pred_n, gt_n)

            epoch_loss += loss.item() * accumulation_steps
            if rank == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item() * accumulation_steps:.4f}",
                    "psnr": f"{batch_psnr:.2f}",
                    "ssim": f"{batch_ssim:.4f}",
                    "lr": f"{scheduler.get_lr()[0]:.6f}"
                })

                # Log
                if global_step % 500 == 0 and global_step > 0:
                    writer.add_scalar("Loss/train_batch", loss.item() * accumulation_steps, global_step)
                    writer.add_scalar("Metrics/train_psnr_batch", batch_psnr, global_step)
                    writer.add_scalar("Metrics/train_ssim_batch", batch_ssim, global_step)
                    writer.add_scalar("LR", scheduler.get_lr()[0], global_step)
                    
                    viz_pred = normalize_tensor(pred_gray[:4])
                    viz_gt = normalize_tensor(gray_gt[:4])
                    grid_pred = make_grid(viz_pred, nrow=2, normalize=False)
                    grid_gt = make_grid(viz_gt, nrow=2, normalize=False)
                    writer.add_image("Train/Pred_Gray", grid_pred, global_step)
                    writer.add_image("Train/GT_Gray", grid_gt, global_step)
            
            # Explicitly delete tensors to free memory
            del sd, gray_gt, sd_single, sd_input, sd_up, pred_gray, loss, pred_n, gt_n

        if rank == 0:
            avg_loss = epoch_loss / max(1, len(train_loader))
            print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.6f}")
            writer.add_scalar("Loss/train_epoch", avg_loss, epoch)

        # Validation
        if (epoch + 1) % config.get("val_interval", 1) == 0:
            model.eval()
            val_psnr_sum = torch.zeros(1).to(device)
            val_ssim_sum = torch.zeros(1).to(device)
            val_count = torch.zeros(1).to(device)

            with torch.no_grad():
                loader = tqdm(val_loader, desc="Validation") if rank == 0 else val_loader
                for val_step, batch in enumerate(loader):
                    if batch is None:
                        continue
                    sd = batch["sd"].to(device)
                    gray_gt = batch["gray_gt"].to(device)

                    sd_single = sd[:, -1, :, :, :]  # [B, 2, 160, 160]
                    sd_input = sd_single.unsqueeze(1)
                    gt_H, gt_W = gray_gt.shape[2], gray_gt.shape[3]
                    sd_up = upsample_sd(sd_input, sensor_height=gt_H, sensor_width=gt_W).squeeze(1)

                    pred_gray = model(sd_up)

                    if pred_gray.shape[2:] != gray_gt.shape[2:]:
                        gray_gt = nn.functional.interpolate(gray_gt, size=pred_gray.shape[2:], mode="bilinear", align_corners=False)

                    pred_gray_n = normalize_tensor(pred_gray.float())
                    gray_gt_n = normalize_tensor(gray_gt.float())

                    for i in range(pred_gray_n.shape[0]):
                        val_psnr_sum += calculate_psnr(pred_gray_n[i : i + 1], gray_gt_n[i : i + 1])
                        val_ssim_sum += calculate_ssim(pred_gray_n[i : i + 1], gray_gt_n[i : i + 1])
                        val_count += 1
                        
                    # Visualization (Rank 0 only)
                    if rank == 0 and val_step % 500 == 0:
                        grid_pred = make_grid(pred_gray_n[:4], nrow=2, normalize=False)
                        grid_gt = make_grid(gray_gt_n[:4], nrow=2, normalize=False)
                        writer.add_image("Val/Pred_Gray", grid_pred, val_step)
                        writer.add_image("Val/GT_Gray", grid_gt, val_step)
                    
                    del sd, gray_gt, sd_single, sd_input, sd_up, pred_gray, pred_gray_n, gray_gt_n

            # Aggregate results from all GPUs
            if world_size > 1:
                dist.all_reduce(val_psnr_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(val_ssim_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(val_count, op=dist.ReduceOp.SUM)

            if rank == 0:
                avg_psnr = (val_psnr_sum / val_count).item()
                avg_ssim = (val_ssim_sum / val_count).item()
                print(f"Val PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f}")
                writer.add_scalar("Val/PSNR", avg_psnr, epoch)
                writer.add_scalar("Val/SSIM", avg_ssim, epoch)

                # Save best
                if avg_psnr > best_psnr:
                    best_psnr = avg_psnr
                    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                    torch.save(state_dict, os.path.join(ckpt_dir, "best_model.pth"))
                    print(f"New best model! PSNR: {best_psnr:.2f}")

        # Save latest (Rank 0 only)
        if rank == 0:
            state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state_dict, os.path.join(ckpt_dir, "latest_model.pth"))

    if rank == 0:
        writer.close()
        print("Training finished!")
    
    cleanup_ddp()


if __name__ == "__main__":
    # 优先使用命令行参数传入的配置文件路径
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        # 否则尝试默认路径：相对于脚本所在位置的 ../config/config.yaml
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "config.yaml")
    
    # 转换为绝对路径
    config_path = os.path.abspath(config_path)
    
    if not os.path.exists(config_path):
        # 兜底尝试根目录下的 config.yaml
        root_config = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")
        if os.path.exists(root_config):
            config_path = root_config
        else:
            raise FileNotFoundError(f"Configuration file not found at {config_path} or {root_config}")
        
    print(f"Loading config from: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    train(config)
