#!/bin/bash
# ==============================================================================
# RoboMaster YOLOv8 训练快速启动脚本
# ==============================================================================
#
# 使用方法:
#   1. 数据准备（首次）：
#      python scripts/prepare_dataset.py --src "C:/Users/PC/Desktop/RM_Photos"
#
#   2. 标注完成后，训练：
#      bash scripts/quick_start_training.sh
#
#   3. 或者一行命令：
#      python scripts/train_yolo.py --data data/dataset/armor.yaml --epochs 300
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATASET_CONFIG="$PROJECT_ROOT/data/dataset/armor.yaml"

echo "=============================================="
echo "  RoboMaster YOLOv8 训练启动"
echo "=============================================="
echo "  项目根目录: $PROJECT_ROOT"
echo "  数据集配置: $DATASET_CONFIG"
echo "=============================================="

# 检查数据集是否存在
if [ ! -f "$DATASET_CONFIG" ]; then
    echo "❌ 数据集配置文件不存在: $DATASET_CONFIG"
    echo ""
    echo "请先运行数据准备脚本："
    echo "  python scripts/prepare_dataset.py --src \"照片文件夹路径\""
    exit 1
fi

# 检查是否有 GPU
python3 -c "
import torch
if torch.cuda.is_available():
    device = '0'
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f'✅ GPU可用: {gpu_name} ({gpu_mem:.1f}GB)')
else:
    device = 'cpu'
    print('⚠️  无GPU，将使用CPU训练（非常慢）')
" || device='cpu'

# 运行训练（使用 YOLOv8s，适合自有数据集）
python3 "$PROJECT_ROOT/scripts/train_yolo.py" \
    --data "$DATASET_CONFIG" \
    --model yolov8s.pt \
    --epochs 300 \
    --batch 16 \
    --imgsz 640 \
    --device 0 \
    --name armor_training \
    --project runs/train
