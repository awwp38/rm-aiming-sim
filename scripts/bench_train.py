#!/usr/bin/env python3
"""
装甲板检测 benchmark: 测量实际训练速度
- 用 yolov8s-pose.yaml 定义架构
- 从 yolov8s.pt 加载 backbone+neck 权重 (backbone共享)
- 训练1个epoch，测量时间
- 输出300epoch训练时长预测
"""
import torch
from ultralytics import YOLO
import time, sys

def load_backbone_weights(model, ckpt_path='yolov8s.pt'):
    """从 yolov8s.pt 加载 backbone+neck 权重，跳过 head"""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['model'].state_dict()
    mm = model.model.state_dict()
    loaded, skipped = 0, 0
    for k, v in sd.items():
        if k in mm and mm[k].shape == v.shape:
            mm[k] = v
            loaded += 1
        else:
            skipped += 1
    model.model.load_state_dict(mm)
    return loaded, skipped

def main():
    print('='*50)
    print('YOLOv8s-Pose Benchmark')
    print('='*50)

    # 1. 加载架构
    t0 = time.time()
    print('加载模型架构...')
    model = YOLO('yolov8s-pose.yaml')
    total_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f'  模型: {len(model.model.model)} layers, {total_params:.1f}M params')

    # 2. 加载预训练权重
    print('加载 yolov8s.pt backbone 权重...')
    loaded, skipped = load_backbone_weights(model)
    print(f'  {loaded} 层加载, {skipped} 层跳过 (head随机)')
    del model  # 释放内存

    torch.cuda.empty_cache()
    print(f'初始化耗时: {time.time()-t0:.1f}s\n')

    # 3. 训练
    print('='*50)
    print('开始 1 epoch 训练...')
    print('配置: imgsz=640, batch=16, workers=4')
    print('增强: mosaic=0, mixup=0, copy_paste=0')
    print('='*50)

    t_train = time.time()
    model = YOLO('yolov8s-pose.yaml')
    load_backbone_weights(model)

    results = model.train(
        data='data/dataset/armor.yaml',
        epochs=1,
        imgsz=640,
        batch=16,
        workers=4,
        device=0,
        patience=0,
        verbose=True,
        project='runs/pose',
        name='bench_640_b16',
        mosaic=0.0,
        copy_paste=0.0,
        mixup=0.0,
        close_mosaic=1,
        warmup_epochs=0,
        save=True,
        plots=False,
        pretrained=False,
    )

    elapsed = time.time() - t_train
    print(f'\n{"="*50}')
    print(f'===== 1 epoch 完成 =====')
    print(f'总耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)')
    train_iters = 5385 // 16  # 336
    val_iters = 1347 // 16    # 84
    total = train_iters + val_iters
    ms_per = elapsed / total * 1000
    print(f'每iter平均: {ms_per:.0f}ms')
    print(f'Train iters: {train_iters}, Val iters: {val_iters}')
    print(f'\n===== 300 epoch 训练时长预测 =====')
    for ep in [100, 200, 300]:
        h = ep * total * ms_per / 1000 / 3600
        print(f'{ep} epoch: {h:.1f}h ({h/24:.1f}天)')
    print(f'{"="*50}')

if __name__ == '__main__':
    main()
