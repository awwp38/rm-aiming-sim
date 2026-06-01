# RM-Armor-Aiming-Sim

> RoboMaster 装甲板自瞄仿真系统 — SOTA 级别，模块化设计，开箱即用

## 项目概述

本项目是一套完整的 RoboMaster 装甲板自瞄系统，包含：
- **检测**：YOLOv8 + TensorRT，延迟 < 5ms
- **追踪**：EKF + 匈牙利匹配 + ReID，ID Switch < 5%
- **控制**：PnP + 弹道补偿 + 双环 PID
- **仿真**：Gazebo + ROS2 一键部署

## 目录结构

```
rm-aiming-sim/
├── config/           # 配置文件 (YAML)
├── detection/        # 目标检测模块
├── tracking/        # 预测追踪模块
├── control/         # 云台控制模块
├── simulation/      # 仿真接口
├── utils/           # 工具类
├── scripts/         # Python 工具脚本
├── docs/            # 文档
└── data/            # 数据和权重
```

## 快速开始

### 1. 编译

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### 2. 运行仿真模式

```bash
# 仿真模式（无需相机和模型）
./rm_aiming --mode sim
```

### 3. 训练模型

```bash
# 准备数据集后
python scripts/train_yolo.py --data data/dataset/armor.yaml --epochs 300
```

### 4. 转换 TensorRT

```bash
python scripts/convert_to_trt.py --onnx best.onnx --fp16
```

### 5. 实机部署

```bash
./rm_aiming --mode real --config config
```

## 性能指标

| 指标 | 目标值 |
|------|--------|
| 检测延迟 | < 5ms (RTX3060 + TensorRT INT8) |
| 端到端延迟 | < 20ms |
| 追踪准确率 | > 95% |
| 帧率 | 60+ FPS |

## 技术栈

- **语言**: C++17 / Python3
- **检测**: YOLOv8 + TensorRT
- **追踪**: EKF + DeepSORT
- **控制**: PID + PnP
- **仿真**: Gazebo Harmonic + ROS2 Jazzy

## 学习路线

详见 [docs/learning_plan.md](docs/learning_plan.md)

## 许可证

Apache-2.0
