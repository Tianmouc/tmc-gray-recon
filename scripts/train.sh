#!/bin/bash
# TMC-gray-recon 训练启动脚本

set -e

echo "=== TMC-gray-recon: SD → Gray Reconstruction ==="

# 可通过参数覆盖 config
CONFIG="${1:-config/naive_unet.yaml}"

if [ ! -f "$CONFIG" ]; then
    echo "Config file not found: $CONFIG"
    # 尝试直接查找根目录下的 config/ 目录
    if [ -f "config/naive_unet.yaml" ]; then
        CONFIG="config/naive_unet.yaml"
    else
        exit 1
    fi
fi

# 指定使用后4张显卡 (假设服务器为8卡机器，即卡 4, 5, 6, 7)
export CUDA_VISIBLE_DEVICES=4,5,6,7

# 设置 PYTHONPATH 以包含 src 目录
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

echo "Using config: $CONFIG"
# 使用 torchrun 启动 DDP 训练，nproc_per_node 为 4
torchrun --nproc_per_node=4 src/train.py "$CONFIG"
