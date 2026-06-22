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
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import math
from torchvision.utils import make_grid

from model import SDGrayNet
from dataset import SDGrayDataset, collate_fn, upsample_sd, calculate_psnr, calculate_ssim
from loss import GrayReconLoss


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Log dir (TensorBoard)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join("runs", timestamp)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # Checkpoints dir (Weights and Configs)
    ckpt_dir = os.path.join("ckpts_tmp", timestamp)
    os.makedirs(ckpt_dir, exist_ok=True)
    # 配置文件现在在根目录的 config/ 下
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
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
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("val_batch_size", 4),
        shuffle=False,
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
        print(f"Loading pretrained: {pretrained}")
        state = torch.load(pretrained, map_location=device, weights_only=False)
        new_state = {k.replace("module.", ""): v for k, v in state.items()}
        # Try to load matching keys (partial load ok)
        model_dict = model.state_dict()
        loaded = {k: v for k, v in new_state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(loaded)
        model.load_state_dict(model_dict)
        print(f"Loaded {len(loaded)}/{len(model_dict)} parameters from checkpoint")

    # Multi-GPU
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")
        model = nn.DataParallel(model)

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
    scaler = GradScaler(enabled=use_amp)

    # Training Loop
    epochs = config["epochs"]
    best_psnr = 0.0
    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        optimizer.zero_grad()
        for batch_idx, batch in enumerate(pbar):
            if batch is None:
                continue

            sd = batch["sd"].to(device, non_blocking=True)
            gray_gt = batch["gray_gt"].to(device, non_blocking=True)

            # sd shape: [B, 2, 2, 160, 160] (time, channel, H, W)
            # We only use one time step for gray reconstruction
            sd_single = sd[:, -1, :, :, :]  # [B, 2, 160, 160] use last time step

            # Upsample SD to GT resolution using tianmoucv
            # Reshape for upsample_sd: expects [B, T, C, H, W]
            sd_input = sd_single.unsqueeze(1)  # [B, 1, 2, 160, 160]
            gt_H, gt_W = gray_gt.shape[2], gray_gt.shape[3]

            sd_up = upsample_sd(sd_input, sensor_height=gt_H, sensor_width=gt_W)  # [B, 1, 2, H, W]
            sd_up = sd_up.squeeze(1)  # [B, 2, H, W]

            # Forward
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_gray = model(sd_up)  # [B, 1, H, W]

                # gray_gt is already [B, 1, H, W] from dataset
                # Ensure spatial dims match (interpolate GT to match pred if needed)
                if pred_gray.shape[2:] != gray_gt.shape[2:]:
                    gray_gt = nn.functional.interpolate(gray_gt, size=pred_gray.shape[2:], mode="bilinear", align_corners=False)

                loss = criterion(pred_gray, gray_gt) / accumulation_steps

            if not torch.isfinite(loss):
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

            # 计算训练指标 (PSNR/SSIM) 用于进度条显示
            with torch.no_grad():
                def normalize_for_metric(x):
                    b = x.shape[0]
                    x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
                    x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
                    return (x - x_min) / (x_max - x_min + 1e-8)
                
                pred_n = normalize_for_metric(pred_gray)
                gt_n = normalize_for_metric(gray_gt)
                batch_psnr = calculate_psnr(pred_n, gt_n)
                batch_ssim = calculate_ssim(pred_n, gt_n)

            epoch_loss += loss.item() * accumulation_steps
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
                
                with torch.no_grad():
                    # Normalize both to [0, 1] per sample for visualization
                    def normalize_viz(x):
                        b = x.shape[0]
                        x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
                        x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
                        return (x - x_min) / (x_max - x_min + 1e-8)

                    viz_pred = normalize_viz(pred_gray[:4])
                    viz_gt = normalize_viz(gray_gt[:4])
                    grid_pred = make_grid(viz_pred, nrow=2, normalize=False)
                    grid_gt = make_grid(viz_gt, nrow=2, normalize=False)
                    writer.add_image("Train/Pred_Gray", grid_pred, global_step)
                    writer.add_image("Train/GT_Gray", grid_gt, global_step)

        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.6f}")
        writer.add_scalar("Loss/train_epoch", avg_loss, epoch)

        # Validation
        if (epoch + 1) % config.get("val_interval", 1) == 0:
            model.eval()
            val_psnr_list = []
            val_ssim_list = []

            with torch.no_grad():
                for val_step, batch in enumerate(tqdm(val_loader, desc="Validation")):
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

                    # Normalize both to [0, 1] per sample for metric calculation and visualization
                    def normalize_viz(x):
                        b = x.shape[0]
                        x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
                        x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
                        return (x - x_min) / (x_max - x_min + 1e-8)

                    pred_gray_n = normalize_viz(pred_gray)
                    gray_gt_n = normalize_viz(gray_gt)

                    for i in range(pred_gray_n.shape[0]):
                        val_psnr_list.append(calculate_psnr(pred_gray_n[i : i + 1], gray_gt_n[i : i + 1]))
                        val_ssim_list.append(calculate_ssim(pred_gray_n[i : i + 1], gray_gt_n[i : i + 1]))
                        
                    # Visualization
                    if val_step % 500 == 0:
                        grid_pred = make_grid(pred_gray_n[:4], nrow=2, normalize=False)
                        grid_gt = make_grid(gray_gt_n[:4], nrow=2, normalize=False)
                        current_val_step = val_step
                        writer.add_image("Val/Pred_Gray", grid_pred, current_val_step)
                        writer.add_image("Val/GT_Gray", grid_gt, current_val_step)

            avg_psnr = sum(val_psnr_list) / max(1, len(val_psnr_list))
            avg_ssim = sum(val_ssim_list) / max(1, len(val_ssim_list))
            print(f"Val PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f}")
            writer.add_scalar("Val/PSNR", avg_psnr, epoch)
            writer.add_scalar("Val/SSIM", avg_ssim, epoch)

            # Save best
            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                torch.save(state_dict, os.path.join(ckpt_dir, "best_model.pth"))
                print(f"New best model! PSNR: {best_psnr:.2f}")

        # Save latest
        state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        torch.save(state_dict, os.path.join(ckpt_dir, "latest_model.pth"))

    writer.close()
    print("Training finished!")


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
