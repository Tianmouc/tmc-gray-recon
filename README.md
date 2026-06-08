# TMC-gray-recon

从天眸传感器的空间差分信号 (SD: SDL + SDR) 重建灰度图。

输入格式是原始rawDiff的SD，缩放到-1～1后，用物理正确上采样至[1, 2, 320, 640]

## 使用方法

```bash
# 修改 config.yaml 中的 data_root 指向数据集
bash train.sh
```

## 依赖
- PyTorch
- tianmoucv (用于 SD 上采样)
- opencv-python
