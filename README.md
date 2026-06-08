# TMC-gray-recon

从天眸传感器的空间差分信号 (SD: SDL + SDR) 重建灰度图。

## 与 TMC-DR 的区别

| 特性 | TMC-DR | TMC-gray-recon |
|------|--------|----------------|
| 目标 | SD+RGB → HDR | SD → 灰度图 |
| 输出通道 | 3 (RGB HDR) | 1 (Gray) |
| 曝光参数 | 需要 AOP/COP EV | 不需要 |
| RGB 输入 | 需要 | 不需要 |
| 光流估计 | RAFT | 不需要 |
| 时序对齐 | DCN Warping | 不需要 |
| 损失函数 | mu-law + VGG + 稳定性损失 | L1 + SSIM |

## 网络结构

从 TMC-DR V3 的纯 SD 分支摘取：

```
SDL + SDR (2ch, 160×160)
    ↓ upsample_cross_conv + bilinear (→ 320×640)
    ↓
FeatureEncoder (多尺度编码)
    ↓ scale1, scale2, scale4
    ↓
GrayDecoder (UNet 解码 + CBAM + SAM)
    ↓
Gray Image (1ch, 320×640)
```

## 数据格式

与 TMC-DR 完全兼容，每个样本目录包含：
- `meta.json` - 元数据
- `gt.exr` - HDR Ground Truth
- `sd_high.npz` / `sd_low.npz` - 包含 `sd0` 和 `sd1` 两个时步的 SD 数据

## 使用方法

```bash
# 修改 config.yaml 中的 data_root 指向数据集
bash train.sh
```

## 依赖

- PyTorch
- tianmoucv (用于 SD 上采样)
- pyexr (读取 EXR 文件)
- opencv-python
