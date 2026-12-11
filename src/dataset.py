import os
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import cv2
import pyexr
from tianmoucv.isp import SD2XY, upsample_cross_conv

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")


def upsample_sd(sd, sensor_height=320, sensor_width=640):
    """
    Upsample SD data to target resolution by converting to Ix and Iy (SD2XY).
    Input sd shape: (B, T, C, H, W) or (T, C, H, W) where C=2, H,W=160,160
    Output shape: (B, T, 2, sensor_height, sensor_width) where 2 channels are Ix, Iy
    """
    original_dim = sd.dim()
    if original_dim == 4:  # (T, C, H, W)
        sd = sd.unsqueeze(0)  # (1, T, C, H, W)

    B, T, C, H, W = sd.shape
    # Flatten Batch and Time dimensions for SD2XY
    sd_flat = sd.reshape(B * T, C, H, W)

    # SD2XY converts raw SD [B*T, 2, H, W] to Ix, Iy [B*T, H, 2W]
    # This preserves the physical meaning of the directional derivatives.
    sdx, sdy = SD2XY(sd_flat)

    # Concatenate Ix and Iy on the channel dimension: [B*T, 2, H, 2W]
    ixy = torch.stack([sdx, sdy], dim=1)

    # Bilinear interpolation to final sensor resolution
    ixy_up = F.interpolate(ixy, size=(sensor_height, sensor_width),
                           mode="bilinear", align_corners=False)

    # Reshape back to original batch/time structure
    res = ixy_up.reshape(B, T, 2, sensor_height, sensor_width)

    if original_dim == 4:
        return res.squeeze(0)
    return res


def read_exr(path):
    try:
        hdr = pyexr.read(path)
        if hdr is None:
            raise RuntimeError(f"Cannot read EXR: {path}")
        hdr = hdr[..., :3]
    except Exception:
        hdr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if hdr is None:
            raise RuntimeError(f"Cannot read EXR: {path}")
        if hdr.ndim == 3 and hdr.shape[2] > 3:
            hdr = hdr[..., :3]
        hdr = hdr[..., ::-1]
    if hdr.ndim == 2:
        hdr = np.repeat(hdr[..., None], 3, axis=-1)
    return hdr.astype(np.float32)


def load_nbit(path, nbits):
    if path.endswith(".npy"):
        img = np.load(path, allow_pickle=False)
    else:
        flag = cv2.IMREAD_UNCHANGED if nbits > 8 else cv2.IMREAD_COLOR
        img = cv2.imread(path, flag)
        if img is None:
            raise RuntimeError(f"Cannot read image: {path}")
    return img.astype(np.float32) / (2 ** nbits - 1)


def compute_luminance(rgb):
    """RGB [H,W,3] → gray [H,W] using BT.709 luma"""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


class SDGrayDataset(Dataset):
    """
    Simplified dataset: reads SD + GT, produces (sd, gray_gt) pairs.
    No RGB, no exposure params, no noise simulation.

    Expected data layout (same as TMC-DR):
      <root>/<sample>/meta.json
      <root>/<sample>/gt.exr
      <root>/<sample>/sd_high.npz  or  sd_low.npz
    """

    def __init__(self, root_dir, mode="train", split_file=None, norm_anchor=1.0, crop_size=None):
        self.root_dir = root_dir
        self.mode = mode
        self.norm_anchor = float(norm_anchor)
        self.crop_size = crop_size  # (H, W) or None

        # Load split
        if split_file and os.path.exists(split_file):
            with open(split_file, "r") as f:
                split_info = json.load(f)
            samples = split_info.get(mode, [])
            print(f"Loaded {len(samples)} samples for {mode} from {split_file}")
        else:
            all_samples = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
            
            # Deterministic split: 90% train, 10% test
            num_total = len(all_samples)
            num_train = int(num_total * 0.9)
            
            # Use a fixed seed for consistent split across runs
            import random as py_random
            rng = py_random.Random(42)
            rng.shuffle(all_samples)
            
            if mode == "train":
                samples = all_samples[:num_train]
            else:
                samples = all_samples[num_train:]
            
            print(f"Auto split: {len(samples)} samples for {mode} (Total: {num_total})")

        # Validate
        valid = []
        for s in samples:
            p = os.path.join(root_dir, s)
            if os.path.exists(os.path.join(p, "meta.json")):
                valid.append(p)
        print(f"[{mode}] {len(valid)}/{len(samples)} valid samples")
        self.sample_dirs = valid

    def __len__(self):
        return len(self.sample_dirs)

    def _load_sd(self, sample_dir, meta):
        """Load SD from npz file, return [2, 2, 160, 160] normalized to [-1, 1]"""
        if meta.get("high_is_8bit", True):
            sd_file = os.path.join(sample_dir, "sd_high.npz")
        else:
            sd_file = os.path.join(sample_dir, "sd_low.npz")

        if not os.path.exists(sd_file):
            # Try the other file
            alt = "sd_low.npz" if "high" in sd_file else "sd_high.npz"
            sd_file = os.path.join(sample_dir, alt)

        with np.load(sd_file, allow_pickle=False) as npz:
            sd0 = npz["sd0"]
            sd1 = npz["sd1"]

        sd = np.stack([sd0, sd1], axis=0).astype(np.float32) / 128.0  # [2, 2, 160, 160]
        return sd

    def __getitem__(self, idx):
        try:
            sample_dir = self.sample_dirs[idx]
            with open(os.path.join(sample_dir, "meta.json"), "r") as f:
                meta = json.load(f)

            # Load GT
            gt_path = os.path.join(sample_dir, "gt.exr")
            gt = read_exr(gt_path)
            gt = gt / max(self.norm_anchor, 1e-6)

            # Random crop
            if self.crop_size and self.mode == "train":
                ch, cw = self.crop_size
                H, W, _ = gt.shape
                if H < ch or W < cw:
                    gt = cv2.resize(gt, (max(W, cw), max(H, ch)), interpolation=cv2.INTER_LINEAR)
                    H, W, _ = gt.shape
                y0 = random.randint(0, H - ch)
                x0 = random.randint(0, W - cw)
                gt = gt[y0 : y0 + ch, x0 : x0 + cw]

            # Gray GT: mean of 3 channels → [H, W] → [1, H, W]
            gray_gt = compute_luminance(gt)
            gray_gt = np.clip(gray_gt, 0, None)  # ensure non-negative
            gray_gt = gray_gt[np.newaxis, :, :].astype(np.float32)

            # Normalize gray GT: use norm_anchor for consistent scaling
            # After dividing by norm_anchor, most values should be in [0, 1]
            # Apply a soft compression (sqrt) for HDR values > 1 to avoid clipping
            gray_gt = np.sqrt(gray_gt)  # sqrt compression: maps [0, ∞) → [0, ∞) with soft range

            # Load SD
            sd = self._load_sd(sample_dir, meta)  # [2, 2, 160, 160]

            return {
                "sd": torch.from_numpy(np.ascontiguousarray(sd)).float(),
                "gray_gt": torch.from_numpy(np.ascontiguousarray(gray_gt)).float(),
                "meta": meta,
            }
        except Exception as e:
            print(f"[WARN] Error loading {self.sample_dirs[idx]}: {e}")
            return None


def collate_fn(batch):
    valid = [b for b in batch if b is not None]
    if len(valid) == 0:
        return None
    if len(valid) < len(batch):
        for _ in range(len(batch) - len(valid)):
            valid.append(random.choice(valid))
    collated = {}
    for key in valid[0].keys():
        if key == "meta":
            collated[key] = [b["meta"] for b in valid]
        else:
            collated[key] = torch.stack([b[key] for b in valid], dim=0)
    return collated


def calculate_psnr(img1, img2, data_range=1.0):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    return (10 * torch.log10(data_range ** 2 / mse)).item()


_SSIM_WINDOW_CACHE = {}

def calculate_ssim(img1, img2, window_size=11, data_range=1.0):
    """Simple SSIM for 1-channel images [B, 1, H, W]"""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    # Gaussian window
    from torch.nn.functional import conv2d

    def _gaussian_window(size, sigma=1.5):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        return g.unsqueeze(0) * g.unsqueeze(1)

    # Use cache to avoid repeated creation and move to GPU
    cache_key = (window_size, img1.device, img1.dtype)
    if cache_key not in _SSIM_WINDOW_CACHE:
        win = _gaussian_window(window_size).unsqueeze(0).unsqueeze(0).to(device=img1.device, dtype=img1.dtype)
        _SSIM_WINDOW_CACHE[cache_key] = win
    else:
        win = _SSIM_WINDOW_CACHE[cache_key]

    mu1 = conv2d(img1, win, padding=window_size // 2)
    mu2 = conv2d(img2, win, padding=window_size // 2)
    mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = conv2d(img1 * img1, win, padding=window_size // 2) - mu1_sq
    sigma2_sq = conv2d(img2 * img2, win, padding=window_size // 2) - mu2_sq
    sigma12 = conv2d(img1 * img2, win, padding=window_size // 2) - mu12

    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()
