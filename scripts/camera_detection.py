#!/usr/bin/env python3
"""
RoboMaster 装甲板实时检测 (YOLO-Pose)
=====================================
用法: python camera_detection.py [camera_id] [conf]

按键:
  Q - 退出
  S - 截图
  D - 切换调试模式
  C - 切换敌方颜色 (红/蓝)

要求: pip install ultralytics opencv-python torch
"""
import cv2, sys, time
import numpy as np
from ultralytics import YOLO

# RM armor class names (14 classes from training dataset)
ARMOR_NAMES = [
    "B1", "B2", "B3", "B4", "B5", "BO", "BS",
    "R1", "R2", "R3", "R4", "R5", "RO", "RS",
]

def main():
    model_path = "runs/pose/runs/train/armor_pose_ft/weights/best.pt"  # FT微调 94.6% mAP
    camera_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    conf_thres = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3

    print(f"Loading model: {model_path}")
    model = YOLO(model_path, task="pose")

    # Try GPU
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU unavailable, using CPU")
    model.to(device)

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print(f"[ERROR] Camera {camera_id} not found")
        return

    print(f"Camera {camera_id}: {cap.get(3):.0f}x{cap.get(4):.0f}")
    print("Controls: Q=quit  S=screenshot  D=debug  C=color")
    print("-" * 50)

    enemy_color = "red"
    debug = False
    frames = 0
    t_start = time.time()
    fps = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed")
            break

        t0 = time.time()
        results = model(frame, conf=conf_thres, imgsz=320, verbose=False, device=device)
        inf_time = (time.time() - t0) * 1000

        for r in results:
            if r.boxes is None:
                continue

            for i, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                score = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                name = ARMOR_NAMES[cls_id] if cls_id < len(ARMOR_NAMES) else f"cls{cls_id}"
                label = f"{name} {score:.2f}"

                # Color by team
                color = (0, 0, 255) if name.startswith("R") else (255, 0, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw keypoints (armor corners)
            if r.keypoints is not None and len(r.keypoints) > 0:
                kp_colors = [(0, 0, 255), (0, 255, 255), (255, 0, 0), (255, 0, 255)]
                for kp_idx, (kp, c) in enumerate(zip(r.keypoints.data[0], kp_colors)):
                    if float(kp[2]) > 0.3:
                        cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, c, -1)

        # HUD
        frames += 1
        if frames % 30 == 0:
            fps = 30 / (time.time() - t_start)
            t_start = time.time()

        hud = [
            f"FPS: {fps:.0f}  {inf_time:.0f}ms",
            f"Enemy: {enemy_color}",
            f"Detections: {len(results[0].boxes) if results[0].boxes else 0}",
        ]
        if debug:
            hud.append(f"Conf: {conf_thres}  Frame: {frames}")

        for j, text in enumerate(hud):
            cv2.putText(frame, text, (10, 25 + j * 22),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.imshow("RoboMaster Armor Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            fn = f"screenshot_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(fn, frame)
            print(f"  Screenshot saved: {fn}")
        elif key == ord('d'):
            debug = not debug
            print(f"  Debug: {'ON' if debug else 'OFF'}")
        elif key == ord('c'):
            enemy_color = "blue" if enemy_color == "red" else "red"
            print(f"  Enemy color: {enemy_color}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {frames} frames, {fps:.0f} avg FPS")

if __name__ == "__main__":
    main()
