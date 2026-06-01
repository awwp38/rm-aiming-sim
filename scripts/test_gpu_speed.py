from ultralytics import YOLO
import torch, time, glob, os

os.chdir('/mnt/d/workbuddy/rm-aiming-sim')

print('=== GPU基本信息 ===')
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM:', torch.cuda.get_device_properties(0).total_memory / 1e9, 'GB')
cc = torch.cuda.get_device_capability(0)
print('CC:', f'{cc[0]}.{cc[1]}')

# 加载模型
model = YOLO('yolov8s-pose.yaml')
model.to('cuda')

# 用实际数据测试推理速度
imgs = sorted(glob.glob('data/dataset/images/train/*.jpg'))[:3]
print('\n=== 单图推理测试（真实装甲板数据）===')
for img in imgs:
    for imgsz in [640, 960, 1280]:
        t0 = time.time()
        results = model(img, imgsz=imgsz, device=0, verbose=False)
        torch.cuda.synchronize()
        fname = os.path.basename(img)
        print(f'{fname} imgsz={imgsz}: {(time.time()-t0)*1000:.0f}ms, 检测到 {len(results[0].keypoints)} 个对象')

print('\n=== 批量推理测试 ===')
for imgsz, batch in [(640,8), (960,4), (1280,4)]:
    imgs_batch = imgs[:min(batch, len(imgs))]
    t0 = time.time()
    results = model(imgs_batch, imgsz=imgsz, device=0, verbose=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    per_img = elapsed / len(imgs_batch) * 1000
    print(f'batch={len(imgs_batch)} imgsz={imgsz}: {elapsed:.2f}s total, {per_img:.0f}ms/img')

print('\n=== 训练速度估算 ===')
# 基于推理速度估算训练速度
# 训练 = 前向 + 反向 + 优化器步，数据增强约增加30-50%开销
imgsz, batch = 1280, 4
inference_ms = 160  # 实测约160ms/img (1280分辨率)
epoch_iters = 5385 // batch  # 1347 iterations
# 训练迭代 = 推理(1x) + 反向(1.5-2x) + 数据增强(0.5-1x) + 优化器(0.2x)
train_ms_per_iter = inference_ms * 4 * 3.5  # 大约4倍开销
epoch_time_min = epoch_iters * train_ms_per_iter / 1000 / 60
print(f'imgsz=1280, batch=4: 每epoch约 {epoch_time_min:.0f} 分钟')
print(f'300 epochs 约 {epoch_time_min*300/60:.0f} 小时')
print(f'\nimgsz=640, batch=8: 每epoch约 {epoch_iters*40*4/1000/60:.0f} 分钟')
print(f'300 epochs 约 {epoch_iters*40*4/1000/60*300/60:.0f} 小时')
