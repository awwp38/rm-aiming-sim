"""
Windows摄像头采集 + WSL GPU推理显示
用法: python win_camera_client.py
"""
import socket, pickle, struct, time, select
import cv2, numpy as np

WSL_HOST = '127.0.0.1'  # WSL and Windows share localhost
PORT = 9999

# Connect to WSL
print("Connecting to WSL GPU server...")
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(10)
try:
    sock.connect((WSL_HOST, PORT))
except:
    print("ERROR: Cannot connect to WSL. Start wsl_gpu_server.py in WSL first!")
    exit(1)
sock.settimeout(1)
print("Connected!")

# Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print(f"Camera: {cap.get(3):.0f}x{cap.get(4):.0f}")

ARMOR_NAMES = ["B1","B2","B3","B4","B5","BO","BS","R1","R2","R3","R4","R5","RO","RS"]

t0 = time.time()
frames = 0

while True:
    ret, frame = cap.read()
    if not ret: break

    # Encode and send
    _, img_encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    data = img_encoded.tobytes()
    msg_size = struct.pack(">L", len(data))
    sock.sendall(msg_size + data)

    # Receive results (non-blocking)
    result_data = ''
    while True:
        ready = select.select([sock], [], [], 0.01)
        if not ready[0]: break
        chunk = sock.recv(4096).decode()
        if not chunk: break
        result_data += chunk
        if '\n' in result_data: break

    # Parse and draw
    if result_data.strip():
        try:
            results = pickle.loads(bytes.fromhex(result_data.strip()))
            ms = results['time_ms']
            dets = results['dets']

            for d in dets:
                x1,y1,x2,y2 = d['bbox']
                cls_id = d['cls']
                conf = d['conf']
                name = ARMOR_NAMES[cls_id] if cls_id < len(ARMOR_NAMES) else f"C{cls_id}"
                color = (0,0,255) if name.startswith('R') else (255,0,0)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, f"{name} {conf:.2f}", (x1,y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            frames += 1
            if frames % 30 == 0:
                fps = 30 / (time.time() - t0)
                t0 = time.time()
                print(f"\r{ms:.0f}ms FPS:{fps:.0f} dets:{len(dets)}  ", end='')

            cv2.putText(frame, f"{ms:.0f}ms FPS:{fps:.0f}WSL GPU", (10,25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.imshow("WSL GPU Detection", frame)

        except:
            pass

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
sock.close()
cv2.destroyAllWindows()
