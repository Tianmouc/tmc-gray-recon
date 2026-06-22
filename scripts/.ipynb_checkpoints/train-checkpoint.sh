#!/bin/bash
# TMC-gray-recon 训练启动脚本

set -e

echo "=== TMC-gray-recon: SD → Gray Reconstruction ==="

# 可通过参数覆盖 config
CONFIG="${1:-./config/naive_unet.yaml}"

if [ ! -f "$CONFIG" ]; then
    echo "Config file not found: $CONFIG"
    exit 1
fi

# 指定使用后4张显卡 (假设服务器为8卡机器，即卡 4, 5, 6, 7)
export CUDA_VISIBLE_DEVICES=4,5,6,7

# 设置 PYTHONPATH 以包含 src 目录
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

python src/train.py
