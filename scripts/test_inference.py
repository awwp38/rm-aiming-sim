#!/usr/bin/env python3
"""
装甲板检测推理测试脚本
用法:
  python scripts/test_inference.py                    # 验证图片推理
  python scripts/test_inference.py --camera           # 摄像头推理
"""
import argparse
import cv2
import torch, time
from pathlib import Path
from ultralytics import YOLO

# 权重路径
WEIGHT_PATH = "/mnt/d/workbuddy/rm-aiming-sim/runs/pose/runs/pose/bench_640_b16/weights/best.pt"
VAL_IMAGES = "/mnt/d/workbuddy/rm-aiming-sim/data/dataset/images/val"
OUTPUT_DIR = "/mnt/d/workbuddy/rm-aiming-sim/outputs/inference_test"
SAVE_DIR = Path(OUTPUT_DIR)
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def load_model():
    """加载训练好的pose模型"""
    print("🔄 加载模型...")
    t0 = time.time()

    # 直接加载.pt文件（包含完整架构+kpt_shape元数据）
    model = YOLO(WEIGHT_PATH)
    model.to("cuda")

    total_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"  ✅ 模型加载完成: {total_params:.1f}M 参数, 耗时 {time.time()-t0:.1f}s")

    if torch.cuda.is_available():
        print(f"  🟢 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"  🟡 使用CPU（预计较慢）")

    return model


def test_on_images(model, max_images=6):
    """在验证集图片上测试"""
    val_path = Path(VAL_IMAGES)
    image_files = sorted(val_path.glob("*.jpg"))[:max_images]

    if not image_files:
        print("❌ 未找到验证集图片")
        return

    print(f"\n📷 在 {len(image_files)} 张验证图片上测试...")
    results_all = model(image_files, imgsz=640, conf=0.25, verbose=False)

    for i, (img_file, res) in enumerate(zip(image_files, results_all)):
        # 读取原图
        img = cv2.imread(str(img_file))

        # 绘制检测结果
        annotated = res.plot(conf=True, kpt_line=True)

        # 保存
        out_path = SAVE_DIR / f"val_result_{i+1:02d}_{img_file.name}"
        cv2.imwrite(str(out_path), annotated)
        print(f"  [{i+1}/{len(image_files)}] {img_file.name}: "
              f"{len(res.boxes)} 目标, {sum(len(k) for k in res.keypoints.xyn) if res.keypoints is not None else 0} 关键点"
              f" → {out_path.name}")

    print(f"\n💾 标注图片已保存到: {SAVE_DIR}/")
    return results_all


def test_on_camera(model, camera_idx=0):
    """摄像头实时测试"""
    print(f"\n📹 尝试打开摄像头 (index={camera_idx})...")

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"  ❌ 摄像头 {camera_idx} 打开失败，尝试 fallback...")
        # 尝试其他index
        for idx in [1, 2]:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                camera_idx = idx
                print(f"  ✅ 摄像头 {idx} 打开成功")
                break
        else:
            print("  ❌ 所有摄像头均无法打开")
            print("  💡 提示: WSL2 需要 USB 直通才能访问摄像头")
            print("  💡 或在 Windows 下直接运行此脚本")
            return

    print(f"  ✅ 摄像头 {camera_idx} 已连接，开始实时检测...")
    print("  按 'q' 退出, 按 's' 保存当前帧")

    fps_display = 0
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ 摄像头读取失败")
            break

        # 推理
        t0 = time.time()
        results = model(frame, imgsz=640, conf=0.25, verbose=False)
        dt = time.time() - t0
        fps_display = 1.0 / dt if dt > 0 else 0

        # 绘制
        annotated = results[0].plot(conf=True, kpt_line=True)
        # 添加FPS显示
        cv2.putText(annotated, f"FPS: {fps_display:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f"目标: {len(results[0].boxes)}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Armor Detection - Press Q to quit", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_path = SAVE_DIR / f"camera_capture_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(save_path), annotated)
            print(f"  📸 已保存: {save_path.name}")

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    total_time = time.time() - start_time
    print(f"\n  📊 平均 FPS: {frame_count/total_time:.1f}, 总处理帧: {frame_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="装甲板检测推理测试")
    parser.add_argument("--camera", action="store_true", help="启用摄像头模式")
    parser.add_argument("--n", type=int, default=6, help="测试图片数量")
    args = parser.parse_args()

    # 加载模型
    model = load_model()

    # 图片测试（默认）
    test_on_images(model, max_images=args.n)

    # 摄像头测试
    if args.camera:
        test_on_camera(model)
    else:
        print("\n💡 提示: 运行 python scripts/test_inference.py --camera 可开启摄像头测试")
