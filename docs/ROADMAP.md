# 项目路线图 (Project Roadmap)

> 计算平台：Jetson Orin NX（达妙科技载板）
> 架构：ARM aarch64 | GPU：Ampere 1024核 + 16 Tensor Cores | 显存：8GB/16GB共享
> TensorRT：JetPack 自带 TensorRT 8.x
> 更新时间：2026-05-31

---

## 一、当前状态

### ✅ 已完成

| 模块 | 状态 | 说明 |
|:----|:----:|:-----|
| **YOLOv8-Pose 训练** | ✅ | 50 epoch + 微调，Pose mAP50=0.745 |
| **C++ 检测框架** | ✅ | IDetector 接口 + YOLOv8 KEYPOINT 模式 |
| **EKF 追踪** | ✅ | 6维像素坐标追踪 + 匈牙利+ReID |
| **PnP 解算** | ✅ | ITERATIVE + 弹道补偿 |
| **双环 PID** | ✅ | 云台控制 |
| **仿真环境** | ✅ | Gazebo + ROS2 |
| **数据集** | ✅ | 5385训练 + 1347验证 |
| **文档体系** | ✅ | CHANGELOG + 交接文档 + 优化方案 + 学习规划 |

---

## 二、平台适配

### Jetson Orin NX 适配要点

| 项目 | 说明 |
|:----|:-----|
| **架构** | ARM aarch64，不能直接用 x86 的 MinGW/Conan |
| **编译方式** | 两种选择：① 在 Orin 上原生编译；② 交叉编译（x86→ARM）|
| **TensorRT** | JetPack 自带 TensorRT 8.5+/8.6+ |
| **模型格式** | .pt → .onnx → TensorRT .engine（trtexec）|
| **INT8 量化** | Orin 支持 INT8 Tensor Core，可进一步加速 |
| **相机** | USB 3.0 工业相机（海康/迈德威视等）或 达妙载板 CSI 接口 |
| **串口** | Orin UART / USB转串口 与 C板通信 |

### 模型导出流程

```
best.pt (PyTorch)
    ↓ yolo export format=onnx
best.onnx (FP32)
    ↓ trtexec --fp16 --saveEngine=best.engine
best.engine (TensorRT FP16)
    ↓ (可选) trtexec --int8 --saveEngine=best_int8.engine
best_int8.engine (TensorRT INT8) ← 更快，需要校准数据集
```

---

## 三、分阶段实施计划

### 阶段 0：平台准备（1-2天）🚀

| 任务 | 说明 |
|:----|:------|
| **0.1 导出 ONNX** | 从 best.pt 导出 FP32 ONNX 模型 |
| **0.2 环境搭建** | 在 Orin 上安装依赖：OpenCV、Eigen3、yaml-cpp 等 |
| **0.3 TensorRT 转换** | 用 trtexec 将 ONNX 转为 FP16 engine |
| **0.4 编译测试** | 用 CMake 在 Orin 上原生编译项目，跑通基础管线 |

**预期产出**：
- `data/weights/armor_yolov8s-pose.engine` ✅
- Orin 上 `./rm_aiming_main --mode sim` 跑通 ✅

### 阶段 1：核心优化（P0，3-4天）🔥

| 任务 | 说明 | 优先级 |
|:----|:------|:-----:|
| **1.1 EKF 3D升级** | 6维→11维整车模型，3D世界坐标追踪 | 🚨 |
| **1.2 自适应噪声** | 根据目标角度动态调整观测噪声 | 🚨 |
| **1.3 运行时调参** | 文件监控+热加载，不用重编 | 🚨 |

### 阶段 2：性能提升（P1，2-3天）✅

| 任务 | 说明 |
|:----|:------|
| **2.1 IPPE加速PnP** | 一行代码改动，快30-50% |
| **2.2 Yaw暴力搜索** | 解决装甲板旋转歧义 |
| **2.3 卡方一致性检验** | EKF 发散自检+自动恢复 |
| **2.4 INT8量化** | 用校准数据集转 INT8 engine，推理更快 |

### 阶段 3：集成测试（2-3天）🧪

| 任务 | 说明 |
|:----|:------|
| **3.1 单元测试** | detector / tracker / control 各模块测试 |
| **3.2 集成测试** | pipeline 端到端测试 |
| **3.3 仿真验证** | Gazebo 场景中跑通全流程 |
| **3.4 实机测试** | Orin 上接相机实测 |

### 阶段 4：实战优化（长期）

| 任务 | 说明 |
|:----|:------|
| **4.1 PnP参数标定** | 相机内参 + 手眼标定 |
| **4.2 实机参数整定** | PID 参数、弹道补偿 |
| **4.3 赛场调试** | 灯光、颜色阈值等现场调优 |
| **4.4 MPC轨迹规划** | （可选）参考同济的长远优化 |

---

## 四、技术选型决策

### 为什么选择 Jetson Orin NX？

| 对比项 | Jetson Orin NX | Manifold 2-C | 自配工控机 |
|:------|:--------------:|:-----------:|:---------:|
| **AI算力** | **100 TOPS** | 21 TOPS | 取决于显卡 |
| **TensorRT** | ✅ 原生支持 | ✅ 支持 | ✅ 支持 |
| **功耗** | 10-25W | 15W | 30W+ |
| **价格** | 约3000 | 约2500 | 2000-5000 |
| **社区支持** | **最广** | DJI 官方 | 自己维护 |

Orin NX 是目前 RM 赛场**最主流的选择**，社区资源丰富，遇到问题容易找到解决方案。

---

## 五、文件索引

| 文件 | 说明 |
|:----|:-----|
| `CHANGELOG.md` | 项目变更记录（每日更新） |
| `docs/learning_plan.md` | 14周学习规划（项目起点） |
| `docs/PROJECT_HANDOVER.md` | 项目交接文档 |
| `docs/PHOTO_COLLECTION_SPEC.md` | 数据集采集规范 |
| `docs/OPTIMIZATION_PLAN.md` | 详细优化方案（代码级） |
| `docs/ROADMAP.md` | 本文件，阶段性路线图 |
| `config/detector.yaml` | 检测器配置 |
| `config/tracker.yaml` | 追踪器配置 |
| `config/control.yaml` | 控制配置 |
