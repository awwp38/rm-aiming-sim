#!/usr/bin/env python3
"""
Windows 摄像头装甲板实时检测
使用说明:
  python scripts/test_camera_win.py

依赖: ultralytics, torch, opencv-python (已安装在 managed Python 3.13 中)
"""
import sys
import time
import cv2
import torch
from ultralytics import YOLO

# 权重路径（Windows路径）
WEIGHT_PATH = r"D:\workbuddy\rm-aiming-sim\runs\pose\runs\pose\bench_640_b16\weights\best.pt"
MODEL_CFG = r"D:\workbuddy\rm-aiming-sim\model_configs\yolov8s-pose.yaml"


def load_model():
    """加载模型"""
    print("Loading model...")
    t0 = time.time()

    # 方法1: 直接加载.pt文件
    try:
        model = YOLO(WEIGHT_PATH)
        print(f"  Loaded from .pt: {time.time()-t0:.1f}s")
    except Exception as e:
        print(f"  .pt load failed ({e}), trying YAML...")
        model = YOLO(MODEL_CFG)
        # 手动加载权重
        sd = torch.load(WEIGHT_PATH, map_location="cpu", weights_only=False)
        mm = model.model.state_dict()
        loaded = 0
        for k, v in sd["model"].state_dict().items():
            if k in mm and mm[k].shape == v.shape:
                mm[k] = v
                loaded += 1
        model.model.load_state_dict(mm)
        print(f"  Manual load: {loaded} layers, {time.time()-t0:.1f}s")

    if torch.cuda.is_available():
        model.to("cuda")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  Using CPU (slower but functional)")

    return model


def main():
    model = load_model()
    print("\nOpening camera...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("Camera ready! Press 'q' to quit, 's' to save frame\n")

    fps = 0
    frame_count = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame read error")
            break

        # 推理
        t0 = time.time()
        results = model(frame, imgsz=640, conf=0.2, verbose=False)
        dt = time.time() - t0
        fps = 1.0 / dt if dt > 0 else 0

        # 绘制
        annotated = results[0].plot(conf=True, kpt_line=True)
        n_boxes = len(results[0].boxes)
        n_kpts = sum(len(k) for k in results[0].keypoints.xyn) if results[0].keypoints else 0

        # 信息叠加
        cv2.rectangle(annotated, (5, 5), (310, 90), (0, 0, 0), -1)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated, f"Boxes: {n_boxes}", (12, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(annotated, f"Keypoints: {n_kpts}", (12, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        cv2.imshow("Armor Detection - q=quit s=save", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_path = rf"D:\workbuddy\rm-aiming-sim\outputs\inference_test\cam_{int(time.time())}.jpg"
            cv2.imwrite(save_path, annotated)
            print(f"Saved: {save_path}")

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    elapsed = time.time() - start
    print(f"\nDone. {frame_count} frames in {elapsed:.1f}s, avg {frame_count/elapsed:.1f} FPS")


if __name__ == "__main__":
    main()
