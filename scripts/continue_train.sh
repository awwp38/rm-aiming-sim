#!/bin/bash
# 继续训练 - 从best.pt继续，防过拟合
TRAIN_DIR="/mnt/d/workbuddy/rm-aiming-sim"
LOG_FILE="/mnt/d/workbuddy/2026-05-31-01-03-16/continue_train.log"

cd "$TRAIN_DIR"
source /home/ubuntu/pytorch_env/bin/activate

> "$LOG_FILE"

echo "========================================" >> "$LOG_FILE"
echo "  Continue training from best.pt" >> "$LOG_FILE"
echo "  Mode: Fine-tune (lr=0.0001, patience=15)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

python3 -c "
from ultralytics import YOLO

# 加载最优模型继续训练
model = YOLO('runs/pose/runs/train/armor_pose_50ep-4/weights/best.pt')

results = model.train(
    data='data/dataset/armor.yaml',
    epochs=50,              # 最多再跑50轮
    batch=24,
    imgsz=640,
    device=0,
    workers=8,
    project='runs/train',
    name='armor_pose_ft',   # fine-tune 新目录

    task='pose',
    
    # 低学习率微调 (1/10)
    optimizer='AdamW',
    lr0=0.0001,
    lrf=0.01,
    warmup_epochs=1,
    weight_decay=0.001,     # 加大正则化

    # 防过拟合 - 保持数据增强
    degrees=5,
    translate=0.1,
    scale=0.3,
    shear=2.0,
    fliplr=0.5,
    mosaic=0.3,
    mixup=0.05,

    # Loss weights
    box=0.05,
    cls=0.5,
    dfl=1.5,
    pose=1.0,
    kobj=1.0,

    # 早停 - 15轮无提升就停
    patience=15,
    save=True,
    save_period=50,
    plots=False,
    verbose=False,
    cache=True,
    amp=True,
)
print('Continue training complete!')
" >> "$LOG_FILE" 2>&1

echo "Training finished at: $(date)" >> "$LOG_FILE"
