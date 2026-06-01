"""
摄像头 + YOLO-Pose 实时检测
用法: python test_camera_yolo.py [camera_id] [conf]
"""
import cv2, sys
import numpy as np
from ultralytics import YOLO
import time

# RM 装甲板编号 (14类)
ARMOR_NAMES = [
    "B1",  # 0
    "B2",  # 1
    "B3",  # 2
    "B4",  # 3
    "B5",  # 4
    "B7",  # 5
    "R1",  # 6
    "R2",  # 7
    "R3",  # 8
    "R4",  # 9
    "R5",  # 10
    "B6",  # 11  (注意: B6 也在数据集中)
    "BS",  # 12  base/sentry?
    "OS",  # 13  outpost/sentinel?
]

def main():
    model_path = "runs/pose/runs/train/armor_pose_50ep-4/weights/best.pt"
    camera_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3

    # 尝试 GPU
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU unavailable, using CPU")

    print(f"Loading: {model_path}")
    model = YOLO(model_path, task="pose")
    model.to(device)
    print(f"Camera {camera_id}, conf={conf}, device={device}")

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print(f"ERROR: camera {camera_id}"); return

    t0 = time.time(); frames = 0; fps = 0
    print("按 q 退出, 按 s 截图\n")

    while True:
        ok, frame = cap.read()
        if not ok: break

        t_inf = time.time()
        results = model(frame, conf=conf, imgsz=640, verbose=False, device=device)
        inf_ms = (time.time() - t_inf) * 1000

        det_count = 0
        for r in results:
            if r.boxes is None: continue
            for i, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                score = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0])

                # RM 编号
                name = ARMOR_NAMES[cls_id] if cls_id < len(ARMOR_NAMES) else f"C{cls_id}"
                label = f"{name} {score:.2f}"

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

            # 装甲板角点
            if r.keypoints is not None and len(r.keypoints) > 0:
                colors = [(0,0,255), (0,255,255), (255,0,0), (255,0,255)]  # BGR
                for kp_idx, (kp, color) in enumerate(zip(r.keypoints.data[0], colors)):
                    if float(kp[2]) > 0.3:
                        cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, color, -1)

            det_count = len(r.boxes)

        frames += 1
        if frames % 30 == 0:
            fps = 30 / (time.time() - t0)
            t0 = time.time()
            print(f"  FPS: {fps:.1f} | {inf_ms:.0f}ms | det: {det_count}")

        cv2.putText(frame, f"FPS: {fps:.0f} {inf_ms:.0f}ms", (10,28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        cv2.imshow("Armor Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('s'):
            fn = f"screenshot_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(fn, frame)
            print(f"  Saved: {fn}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {frames} frames")

if __name__ == "__main__":
    main()
