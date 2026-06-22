import torch
import torch.nn as nn
import torch.nn.functional as F


class GrayReconLoss(nn.Module):
    """
    Loss for SD→Gray reconstruction.
    Simple L1 + SSIM loss on single-channel gray images.
    """

    def __init__(self, l1_weight=1.0, ssim_weight=0.2):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        # pred, target: [B, 1, H, W]
        
        # Normalize both to [0, 1] per sample to handle exposure gap
        def normalize(x):
            b = x.shape[0]
            x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
            x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
            return (x - x_min) / (x_max - x_min + 1e-8)

        pred_n = normalize(pred)
        target_n = normalize(target)

        # L1 loss on normalized images
        loss_l1 = self.l1(pred_n, target_n)

        # SSIM-based loss (1 - SSIM) on normalized images
        loss_ssim = 0.0
        if self.ssim_weight > 0:
            C1 = 0.01 ** 2
            C2 = 0.03 ** 2
            # Simple box-filter SSIM
            kernel_size = 7
            padding = kernel_size // 2
            avg_pool = nn.functional.avg_pool2d

            mu1 = avg_pool(pred_n, kernel_size, stride=1, padding=padding)
            mu2 = avg_pool(target_n, kernel_size, stride=1, padding=padding)
            mu1_sq = mu1 ** 2
            mu2_sq = mu2 ** 2
            mu12 = mu1 * mu2

            sigma1_sq = avg_pool(pred_n * pred_n, kernel_size, stride=1, padding=padding) - mu1_sq
            sigma2_sq = avg_pool(target_n * target_n, kernel_size, stride=1, padding=padding) - mu2_sq
            sigma12 = avg_pool(pred_n * target_n, kernel_size, stride=1, padding=padding) - mu12

            ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
            loss_ssim = 1.0 - ssim_map.mean()

        return self.l1_weight * loss_l1 + self.ssim_weight * loss_ssim
