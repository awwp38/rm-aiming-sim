"""
WSL GPU推理服务：接收Windows传来的图像帧，返回检测结果
在WSL里运行: source pytorch_env/bin/activate && python wsl_gpu_server.py
"""
import socket, pickle, struct, time
import numpy as np
import cv2
from ultralytics import YOLO

HOST = '0.0.0.0'
PORT = 9999

print("Loading model...")
model = YOLO('runs/pose/runs/train/armor_pose_ft/weights/best.pt')
print("GPU ready. Waiting for camera frames...")

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind((HOST, PORT))
sock.listen(1)

conn, addr = sock.accept()
print(f"Client connected: {addr}")

data = b''
payload_size = struct.calcsize(">L")

while True:
    # Receive message size
    while len(data) < payload_size:
        packet = conn.recv(4096)
        if not packet: break
        data += packet
    
    if not data: break
    msg_size = struct.unpack(">L", data[:payload_size])[0]
    data = data[payload_size:]

    # Receive frame
    while len(data) < msg_size:
        data += conn.recv(4096)
    
    frame_data = data[:msg_size]
    data = data[msg_size:]

    # Decode and run inference
    frame = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
    t0 = time.time()
    results = model(frame, imgsz=640, verbose=False)
    ms = (time.time() - t0) * 1000

    # Extract detections
    dets = []
    for r in results:
        if r.boxes is None: continue
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            dets.append({
                'bbox': [x1,y1,x2,y2],
                'cls': int(box.cls[0]),
                'conf': float(box.conf[0])
            })

    # Send back results
    result_data = pickle.dumps({'time_ms': ms, 'dets': dets}, 0).hex().encode()
    conn.sendall(result_data + b'\n')
    print(f"\r{ms:.0f}ms, {len(dets)} dets   ", end='')

conn.close()
sock.close()
