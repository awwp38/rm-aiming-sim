# RM-Armor-Aiming-Sim — RoboMaster 装甲板自瞄仿真系统

> **目标**：从头构建一套 SOTA 级别的 RoboMaster 装甲板自瞄仿真系统，模块化设计，仿真验证通过后仅需更换接口层即可部署到真实机器人。

---

## 一、系统总览

### 1.1 架构图

```
┌──────────────────────────────────────────────────────────────┐
│                     RM-Armor-Aiming-Sim                      │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐     ┌──────────────┐     ┌────────────┐ │
│  │   Gazebo     │────▶│  Detection   │────▶│  Tracking  │ │
│  │  Simulator   │     │   Module     │     │   Module   │ │
│  │  (相机仿真)   │     │  (YOLOv8+TRT)│     │  (EKF+ReID)│ │
│  └──────────────┘     └──────────────┘     └────────────┘ │
│          │                    │                    │        │
│          ▼                    ▼                    ▼        │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                    Control Module                     │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │  │
│  │  │ PnP解算  │  │弹道解算  │  │  双环PID云台控制  │  │  │
│  │  └──────────┘  └──────────┘  └──────────────────┘  │  │
│  └──────────────────────────────────────────────────────┘  │
│                              │                              │
│                              ▼                              │
│                    ┌──────────────────┐                    │
│                    │  ROS2 通信接口    │                    │
│                    │ (可替换为串口/CAN) │                    │
│                    └──────────────────┘                    │
└──────────────────────────────────────────────────────────────┘
```

### 1.2 技术选型

| 层级 | 技术 | 版本 | 说明 |
|------|------|------|------|
| 仿真器 | Gazebo Harmonic | 8.x | 官方 OSS 推荐 |
| 通信框架 | ROS2 Jazzy | 3.x | 最新的 ROS2 LTS |
| 目标检测 | YOLOv8s | latest | 精度与速度平衡最优 |
| 推理加速 | TensorRT | 10.x | INT8 量化，延迟 < 5ms |
| 预测追踪 | EKF + DeepSORT | - | SOTA 追踪方案 |
| 云台控制 | 双环 PID | - | 实战验证可靠 |
| 开发语言 | C++17 / Python3 | - | 核心 C++，工具 Python |

---

## 二、模块详细规格

### 2.1 Detection Module — 目标检测

**功能**：从相机图像中检测装甲板目标

**输入**：`cv::Mat` (相机图像) 或 Gazebo 仿真图像话题

**输出**：
```cpp
struct ArmorObject {
    int id;                    // 装甲板 ID (0-9 数字)
    int team_color;            // 0=Red, 1=Blue
    cv::Rect2d bbox;           // 检测框
    std::vector<cv::Point2d> kps; // 4个角点 (PnP用)
    float confidence;          // 置信度
    uint64_t timestamp;         // 检测时间戳
};
```

**算法规格**：
- 模型：YOLOv8s + 自定义装甲板数据集训练
- 预处理：640×640 letterbox 缩放
- 后处理：NMS (IoU=0.4, 置信度阈值=0.5)
- 推理延迟目标：< 5ms (RTX3060+TensorRT INT8)
- 额外输出：装甲板角点 (使用 YOLOv8-Pose 或自定义头)

**仿真接口**：
```cpp
class IDetector {
public:
    virtual std::vector<ArmorObject> detect(const cv::Mat& img) = 0;
    virtual void loadModel(const std::string& path) = 0;
    virtual ~IDetector() = default;
};
// 实机部署：实现 CameraDetector (真实相机)
// 仿真部署：实现 SimDetector (Gazebo 图像话题订阅)
```

### 2.2 Tracking Module — 预测追踪

**功能**：关联检测结果，追踪目标轨迹，预测未来位置

**核心算法**：
1. **匈牙利匹配**：关联检测框与追踪轨迹
2. **卡尔曼滤波 (EKF)**：状态 [x, y, vx, vy, ax, ay]
3. **目标重识别 (ReID)**：防止切换目标跳变
4. **轨迹平滑**：指数移动平均

**输入**：`std::vector<ArmorObject>` (检测结果)

**输出**：
```cpp
struct TrackedTarget {
    int track_id;
    int armor_id;           // 装甲板数字ID
    int team_color;
    cv::Point2d position;   // 当前位置 (像素)
    cv::Point2d velocity;    // 速度 (像素/s)
    cv::Point2d predicted;  // 预测位置 (0.05s后)
    float confidence;
    uint64_t last_seen;
};
```

### 2.3 Control Module — 云台控制

**功能**：PnP解算 + 弹道补偿 + PID云台控制

**PnP 解算**：
- 已知装甲板实际尺寸：宽度 140mm，高度 125mm（小装甲板）
- 使用 `solvePnP` + `RODRIGUES` 求解相机坐标系下的三维位置
- 输出：pitch (俯仰角), yaw (偏航角)

**弹道解算**：
- 抛物线模型：考虑重力补偿
- 空气阻力：二次阻力模型
- 枪口初速度：实测标定（默认 28m/s）
- 输出：补偿后的射击角度

**PID 控制**：
- 外环：角度环（目标角度 - 当前角度 → 目标速度）
- 内环：速度环（目标速度 × P - 当前速度 → PWM输出）
- 参数可配置，存储于 YAML

**坐标系变换**：
```
像素坐标 → 相机坐标 → 机器人坐标 → 云台坐标
     ↓          ↓           ↓           ↓
  detect()   PnP解算   外参标定    云台电机
```

### 2.4 Simulation Module — 仿真接口

**Gazebo 仿真环境**：
- 仿真器：Gazebo Harmonic (ROS2 Jazzy)
- 地图：标准 RM 比赛场地
- 目标生成：敌方机器人随机运动（直线/旋转/变速）
- 相机仿真：订阅 Gazebo image topic

**仿真接口抽象**：
```cpp
class ISensorSource {
public:
    virtual cv::Mat getFrame() = 0;        // 获取当前帧
    virtual bool isOpened() = 0;           // 连接状态
    virtual ~ISensorSource() = default;
};
// 仿真：GazeboImageSource (订阅ROS2图像话题)
// 实机：CameraSource (工业相机/MVS SDK)
```

### 2.5 Communication Module — 通信接口

**仿真模式**：ROS2 Topic 通信
- `/armor_detection` → 发布检测结果
- `/gimbal/cmd` → 订阅云台控制指令
- `/gimbal/feedback` → 发布云台反馈

**实机模式**：串口/CAN 通信
- 协议：自定义二进制协议 (电控约定)
- 波特率：115200 / 921600
- 预留接口，通过宏切换

---

## 三、数据流

```
[仿真/相机] 
     │ cv::Mat
     ▼
[ISensorSource]     ← 接口抽象，仿真/实机切换点1
     │ cv::Mat
     ▼
[IDetector]         ← 接口抽象，仿真/实机切换点2
     │ vector<ArmorObject>
     ▼
[Tracker]            ← 纯算法，无平台依赖
     │ vector<TrackedTarget>
     ▼
[ArmorSolver]        ← PnP + 弹道解算
     │ TargetAngle
     ▼
[GimbalController]   ← PID控制
     │ GimbalCommand
     ▼
[ICommInterface]     ← 接口抽象，仿真/实机切换点3
     │ ROS2 Topic / 串口
     ▼
[执行器/仿真器]
```

---

## 四、关键配置文件

**config/arms.yaml** — 检测器配置
```yaml
detector:
  model_path: "data/weights/armor_yolov8s.engine"
  conf_thres: 0.5
  iou_thres: 0.4
  input_size: [640, 640]
  device: "cuda:0"  # or "cpu"
```

**config/tracker.yaml** — 追踪器配置
```yaml
tracker:
  max_age: 30        # 最大未命中帧数
  min_hits: 3        # 最小命中帧数（确认识别）
  iou_threshold: 0.3 # 匈牙利匹配 IoU 阈值
  kalman:
    process_noise: 0.1
    measure_noise: 1.0
```

**config/control.yaml** — 控制参数
```yaml
control:
  gimbal:
    pitch_P: 8.0
    pitch_I: 0.0
    pitch_D: 0.5
    yaw_P: 8.0
    yaw_I: 0.0
    yaw_D: 0.5
    max_speed: 3.0  # rad/s
  ballistic:
    init_velocity: 28.0  # m/s
    gravity: 9.8
    air_resistance: 0.0
  armor_size:
    small: [0.140, 0.125]  # 小装甲板 W×H (m)
    large: [0.230, 0.125]  # 大装甲板 W×H (m)
```

**config/camera.yaml** — 相机参数
```yaml
camera:
  fx: 886.5
  fy: 886.5
  cx: 320.0
  cy: 240.0
  k1: 0.0
  k2: 0.0
  p1: 0.0
  p2: 0.0
  width: 640
  height: 480
  fps: 120
```

---

## 五、目录结构

```
rm-aiming-sim/
├── SPEC.md                    # 本规格文档
├── README.md                  # 项目说明
├── requirements.txt           # Python 依赖
├── CMakeLists.txt            # C++ 构建配置
├── config/
│   ├── arms.yaml             # 装甲板尺寸配置
│   ├── tracker.yaml          # 追踪器配置
│   ├── control.yaml          # 控制参数
│   └── camera.yaml           # 相机内参
├── detection/
│   ├── detector.h            # 检测器基类
│   ├── yolo_detector.h       # YOLOv8 实现
│   ├── yolo_detector.cpp
│   └── sim_detector.h        # 仿真检测器
├── tracking/
│   ├── tracker.h             # 追踪器基类
│   ├── ekf_tracker.h         # EKF 追踪器
│   ├── ekf_tracker.cpp
│   ├── hungarian.h           # 匈牙利匹配
│   └── reid.h                # 重识别模块
├── control/
│   ├── armor_solver.h        # PnP + 弹道解算
│   ├── armor_solver.cpp
│   ├── gimbal_controller.h   # 云台 PID 控制
│   └── gimbal_controller.cpp
├── simulation/
│   ├── sensor_source.h       # 传感器源接口
│   ├── gazebo_source.h       # Gazebo 图像源
│   ├── ros2_bridge.h         # ROS2 通信桥接
│   └── world/
│       ├── rm_field.sdf     # 场地模型
│       └── armor_target.sdf  # 装甲板目标模型
├── utils/
│   ├── camera_calib.h        # 相机标定工具
│   ├── Logger.h              # 日志系统
│   └── types.h               # 公共类型定义
├── data/
│   ├── dataset/             # 装甲板数据集
│   └── weights/            # 模型权重
├── scripts/
│   ├── train_yolo.py        # YOLOv8 训练脚本
│   ├── convert_to_trt.py    # 转换为 TensorRT
│   └── data_generator.py    # 仿真数据生成
├── docs/
│   ├── learning_plan.md      # 学习规划（你的）
│   └── deployment.md         # 实机部署指南
├── build/                    # 编译产物（不提交）
└── test/
    ├── test_detector.cpp
    ├── test_tracker.cpp
    └── test_integration.cpp
```

---

## 六、性能指标（目标）

| 指标 | 目标值 | 说明 |
|------|--------|------|
| 检测延迟 | < 5ms | TensorRT INT8 @ 640×640 |
| 端到端延迟 | < 20ms | 检测→追踪→控制 |
| 追踪准确率 | > 95% | ID switch < 5% |
| 预测精度 | < 3px RMS | 50ms 预测误差 |
| 击杀时间 | < 0.8s | 旋转靶测试 |
| 帧率 | 60+ FPS | 全流程 |

---

## 七、SOTA 技术亮点

1. **YOLOv8-Pose 端到端角点检测**：一次前向传播同时输出检测框和四个角点，无需后处理几何拟合
2. **EKF + 交互式多模型IMM**：对方加速/匀速/转弯混合运动模式自适应
3. **DeepSORT ReID**：装甲板数字 ID 重识别，防止切换目标跳变
4. **双层预测架构**：像素级 EKF 预测 + 角度级 PID 前馈
5. **弹道实时补偿**：考虑重力 + 空气阻力 + 枪口偏移
6. **模块化接口设计**：仿真到实机仅需替换 3 个接口类

---

## 八、验收标准

### 仿真验收
- [ ] Gazebo 仿真器正常启动，场景渲染正常
- [ ] 敌方目标在场地内随机运动
- [ ] 相机图像实时订阅，帧率 ≥ 60FPS
- [ ] YOLOv8 检测器检测率 ≥ 95%（仿真环境下）
- [ ] EKF 追踪不丢帧，ID 切换率 < 5%
- [ ] 云台 PID 控制追踪误差 < 5°
- [ ] 整体延迟 < 30ms

### 实机验收（预留）
- [ ] 部署到 Jetson NX，延迟 < 50ms
- [ ] 120FPS 工业相机采图正常
- [ ] 旋转靶命中率 ≥ 80%
- [ ] 对方机器人高速移动时稳定追踪
