#!/bin/bash
# WSL-side training launcher - optimized for GPU utilization
# Disables IO-heavy visualization, enables RAM caching

TRAIN_DIR="/mnt/d/workbuddy/rm-aiming-sim"
LOG_FILE="/mnt/d/workbuddy/2026-05-31-01-03-16/train_50ep.log"

cd "$TRAIN_DIR"
source /home/ubuntu/pytorch_env/bin/activate

# Clear old log
> "$LOG_FILE"

echo "========================================" >> "$LOG_FILE"
echo "  Training started: $(date)" >> "$LOG_FILE"
echo "  Mode: PERFORMANCE (plots=off, cache=on, workers=8)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

exec python3 scripts/train_yolo.py \
    --data data/dataset/armor.yaml \
    --epochs 50 \
    --batch 24 \
    --imgsz 640 \
    --device 0 \
    --workers 8 \
    --project runs/train \
    --name armor_pose_50ep \
    >> "$LOG_FILE" 2>&1
