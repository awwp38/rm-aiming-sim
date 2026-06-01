# RoboMaster 装甲板自瞄 — 完整学习规划

> 本文档是配套 `rm-aiming-sim` 项目的学习指南。按顺序学完，你将具备独立搭建 SOTA 自瞄系统的能力。

---

## 学习目标

1. **基础**：理解 RM 自瞄的完整 pipeline
2. **核心**：掌握检测→追踪→控制全链路
3. **实战**：完成 Gazebo 仿真验证
4. **进阶级**：部署到 Jetson 实机

---

## 预备知识（1周）

### 数学基础（必须）
- [ ] **线性代数**：矩阵运算、特征值、Eigen 库使用
  - 资源：B站 3Blue1Brown《线性代数的本质》
  - 练习：用 Eigen 实现矩阵乘法、逆运算、特征分解

- [ ] **概率统计**：高斯分布、协方差、贝叶斯公式
  - 资源：Khan Academy 概率课程
  - 重点：理解"不确定性"在追踪中的意义

- [ ] **几何光学**：小孔成像模型、相机内参、镜头畸变
  - 资源：SLAM 十四讲第二章
  - 重点：张正友标定法的原理

### 编程基础
- [ ] **C++**：类、模板、智能指针、多线程
  - 资源：《C++ Primer》/ B站 C++教程
  - 练习：参考 `utils/types.h` 写一个自己的数据结构

- [ ] **Python**：NumPy、OpenCV、PyTorch 基础
  - 资源：莫烦 Python 教程
  - 练习：读懂 `scripts/train_yolo.py`

- [ ] **Linux**：命令行、CMake、Git、SSH
  - 练习：在 Linux 下编译运行本项目

---

## Phase 1：RM 视觉基础（2周）

### 1.1 RoboMaster 视觉组认知
- [ ] 观看 RM 比赛视频，理解视觉组职责
- [ ] 了解比赛规则：装甲板尺寸、场地尺寸、机器人尺寸
- [ ] 熟悉视觉组与其他组（电控、机械）的配合方式

**核心知识**：
```
装甲板（小）: 140mm × 125mm
装甲板（大）: 230mm × 125mm
场地尺寸: 8m × 5m
相机高度: 约 0.3m（步兵云台）
目标距离: 0.5m ~ 8m
目标速度: 0 ~ 3m/s
```

### 1.2 传统视觉方法（OpenCV）
- [ ] **图像预处理**：灰度、模糊、形态学操作
- [ ] **色彩空间**：RGB、HSV、Lab，理解为什么用 HSV 提取灯条
- [ ] **轮廓检测**：findContours、筛选（面积、长宽比、角度）
- [ ] **灯条匹配**：成对灯条 → 装甲板
- [ ] **装甲板分类**：数字/图形识别（可选）

**实战任务**：
```
用纯 OpenCV 识别一张装甲板图片
输入：装甲板照片
输出：装甲板框、类别
参考：utils/types.h 中的 ArmorObject 结构
```

### 1.3 坐标系与标定
- [ ] 相机内参标定（张正友法）
  - 工具：ROS calibrate camera
  - 输出：fx, fy, cx, cy, k1, k2, p1, p2

- [ ] 手眼标定（眼在手上 vs 眼在手外）
  - 了解标定原理即可，实机才需要做

- [ ] 坐标系变换链
  ```
  像素坐标 → 相机坐标 → 机器人坐标 → 云台坐标 → 世界坐标
  ```

**实战任务**：
```
修改 config/camera.yaml 中的内参
理解参数含义
```

---

## Phase 2：深度学习检测（3周）

### 2.1 目标检测基础
- [ ] 了解 CNN 基本原理（卷积、池化、激活）
- [ ] 了解 One-stage vs Two-stage 检测器
- [ ] 了解 YOLO 系列发展（v1-v8）
- [ ] 理解 anchor、bbox、NMS 的概念

**资源**：
- YOLOv8 官方文档：docs.ultralytics.com
- B站：YOLOv8 原理讲解视频

### 2.2 数据集构建
- [ ] **数据采集**：
  - 仿真器生成（推荐）
  - 真实拍摄（麻烦但真实）
  - 公开数据集（RM 社区有）

- [ ] **数据标注**：
  - 工具：Labelme / CVAT / Roboflow
  - 格式：YOLO txt（class x_center y_center width height）
  - 注意：标注质量直接影响模型效果

- [ ] **数据增强**：
  - 几何变换：旋转、翻转、缩放、裁剪
  - 色彩变换：亮度、对比度、HSV 偏移
  - 模拟干扰：运动模糊、光照变化

**实战任务**：
```
在 config/dataset/ 下准备一个小数据集（50张图）
用 Labelme 标注装甲板
修改 scripts/train_yolo.py 的 data 参数
训练 50 个 epoch，观察 loss 下降
```

### 2.3 模型训练
- [ ] 环境配置：CUDA、cuDNN、PyTorch
- [ ] 预训练模型：YOLOv8s（推荐，速度精度平衡）
- [ ] 超参数调优：
  - 学习率：0.001 ~ 0.0001
  - Batch size：16 ~ 64
  - Epochs：100 ~ 500
- [ ] 早停策略：patience=50

**训练命令**：
```bash
cd rm-aiming-sim
python scripts/train_yolo.py \
    --data data/dataset/armor.yaml \
    --model yolov8s \
    --epochs 300 \
    --batch 16 \
    --device 0
```

### 2.4 模型部署（TensorRT）
- [ ] 理解 TensorRT 是什么、为什么用它
- [ ] ONNX 导出：`model.export(format='onnx')`
- [ ] TensorRT 加速：`scripts/convert_to_trt.py`
- [ ] INT8 量化（进阶）：需要校准数据

**部署命令**：
```bash
# FP16 推理
python scripts/convert_to_trt.py --onnx best.onnx --fp16

# INT8 推理
python scripts/convert_to_trt.py --onnx best.onnx --int8 --calib-dir data/calibration
```

**实战任务**：
```
1. 用自己的数据集训练 YOLOv8s
2. 导出 ONNX
3. 转换为 TensorRT engine
4. 修改 config/detector.yaml 的 model_path
5. 运行 main.cpp，观察检测效果
```

---

## Phase 3：预测追踪（2周）

### 3.1 卡尔曼滤波原理
- [ ] 理解状态空间模型
- [ ] 理解预测（Predict）和更新（Update）两步
- [ ] 理解协方差矩阵的意义
- [ ] 阅读 `tracking/ekf_tracker.h` 的实现

**数学推导**（必须亲手推一遍）：
```
Predict:
  x̂ₖ₊₁ = F · x̂ₖ
  Pₖ₊₁ = F · Pₖ · Fᵀ + Q

Update:
  K = Pₖ · Hᵀ · (H · Pₖ · Hᵀ + R)⁻¹
  x̂ₖ = x̂ₖ + K · (z - H · x̂ₖ)
  Pₖ = (I - K · H) · Pₖ
```

**资源**：
- B站：卡尔曼滤波原理讲解
- 交大视觉培训：http://sjtu-robomaster-team.github.io/vision-learning-6/
- 书籍：《概率机器人》第一章

### 3.2 多目标追踪
- [ ] **匈牙利匹配**：用 IoU 或距离作为代价矩阵
- [ ] **Track ID 管理**：新建、确认、删除
- [ ] **目标重识别（ReID）**：用特征向量区分不同目标
- [ ] **DeepSORT 思想**：检测 + 重识别

**实战任务**：
```
阅读 tracking/ekf_tracker.cpp
理解：
  - 为什么用 EKF 而不是普通 KF？
  - max_age 和 min_hits 的作用？
  - 如何避免 ID Switch？
修改 config/tracker.yaml 参数，观察追踪效果
```

### 3.3 轨迹预测
- [ ] **短期预测**：基于速度和加速度的外推
- [ ] **预测时域**：选多少毫秒？（推荐 50ms）
- [ ] **平滑处理**：EMA 指数平滑

---

## Phase 4：云台控制（2周）

### 4.1 PID 控制原理
- [ ] 理解比例、积分、微分的作用
- [ ] 理解积分饱和（anti-windup）
- [ ] 理解微分滤波（减少噪声放大）
- [ ] 阅读 `control/gimbal_controller.cpp`

### 4.2 双环 PID
- [ ] 外环：角度环（目标角度 → 目标速度）
- [ ] 内环：速度环（目标速度 → PWM 输出）
- [ ] 为什么需要双环？单环的缺点

**调试口诀**：
```
先调 P：响应速度和振荡
再加 D：抑制超调和振荡
后加 I：消除稳态误差
I 要设上限，防止积分饱和
```

### 4.3 PnP 解算
- [ ] 理解 `solvePnP` 的原理
- [ ] 理解 4 个角点 → 3D 位置的映射
- [ ] 阅读 `control/armor_solver.cpp`

### 4.4 弹道补偿
- [ ] 抛物线弹道模型
- [ ] 重力补偿公式
- [ ] 空气阻力（进阶）
- [ ] 枪口偏移补偿

**实战任务**：
```
1. 修改 config/control.yaml 的 PID 参数
2. 观察云台响应特性
3. 找到 P、I、D 的合适值
```

---

## Phase 5：仿真验证（2周）

### 5.1 Gazebo + ROS2 环境搭建
- [ ] 安装 Ubuntu 22.04
- [ ] 安装 ROS2 Jazzy
- [ ] 安装 Gazebo Harmonic
- [ ] 安装 rmoss_gazebo

**安装步骤**：
```bash
# ROS2 Jazzy
wget https://raw.githubusercontent.com/ros/rosdistro/master/ros-jazzy-desktop-full-archive-keyring.deb
sudo dpkg -i ros-jazzy-desktop-full-archive-keyring.deb
sudo apt update
sudo apt install ros-jazzy-desktop-full

# Gazebo Harmonic (Harmonic is Gazebo Garden)
sudo apt install gazebo-harmonic

# rmoss_gazebo
cd ~/ros2_ws/src
git clone https://github.com/robomaster-oss/rmoss_gazebo.git
cd ~/ros2_ws
colcon build --packages-select rmoss_gz_base rmoss_gz_cam rmoss_gz_plugins rmoss_gz_resources
source install/setup.bash
ros2 launch rmoss_gz_bringup rm_field.launch.py
```

### 5.2 仿真测试
- [ ] 启动仿真环境
- [ ] 生成移动目标
- [ ] 验证检测效果
- [ ] 验证追踪效果
- [ ] 验证云台控制效果

**调试命令**：
```bash
# 启动仿真
ros2 launch rmoss_gz_bringup rm_field.launch.py

# 启动检测
ros2 run rm_aiming rm_aiming --mode sim

# 查看图像
ros2 run rqt_image_view rqt_image_view
```

### 5.3 性能调优
- [ ] 降低延迟：Pipeline 并行化、减少拷贝
- [ ] 提高帧率：多线程、批处理
- [ ] 优化内存：对象池、避免分配

---

## Phase 6：实机部署（2周）

### 6.1 硬件准备
- [ ] Jetson NX / AGX Xavier
- [ ] 工业相机（MV/海康/大恒）
- [ ] 镜头选型（焦距计算）
- [ ] 云台电机（6020/2006）

### 6.2 相机配置
- [ ] 曝光设置（固定曝光，禁止自动曝光）
- [ ] 增益设置
- [ ] 分辨率和帧率（推荐 640×480 @ 120fps）
- [ ] 触发模式（外触发 vs 软触发）

### 6.3 模型部署
- [ ] 在 Jetson 上安装 TensorRT
- [ ] 移植 YOLOv8 TensorRT 推理代码
- [ ] INT8 量化（关键优化）
- [ ] 实测延迟和帧率

### 6.4 联调测试
- [ ] 与电控联调（串口通信协议）
- [ ] 手眼标定
- [ ] 旋转靶测试（低速 → 高速）
- [ ] 极端情况测试（反光、低光、多目标）

---

## 学习路线总结

```
┌──────────────────────────────────────────────────────┐
│                  预备知识（1周）                      │
│  线性代数 + 概率统计 + 编程基础                        │
└─────────────────┬────────────────────────────────────┘
                  ▼
┌──────────────────────────────────────────────────────┐
│             Phase 1: RM 视觉基础（2周）               │
│  OpenCV 检测 + 坐标系标定                             │
└─────────────────┬────────────────────────────────────┘
                  ▼
┌──────────────────────────────────────────────────────┐
│            Phase 2: 深度学习检测（3周）               │
│  YOLOv8 训练 + TensorRT 部署                          │
└─────────────────┬────────────────────────────────────┘
                  ▼
┌──────────────────────────────────────────────────────┐
│            Phase 3: 预测追踪（2周）                    │
│  卡尔曼滤波 + 多目标追踪                               │
└─────────────────┬────────────────────────────────────┘
                  ▼
┌──────────────────────────────────────────────────────┐
│            Phase 4: 云台控制（2周）                   │
│  PID 控制 + PnP + 弹道补偿                            │
└─────────────────┬────────────────────────────────────┘
                  ▼
┌──────────────────────────────────────────────────────┐
│            Phase 5: 仿真验证（2周）                   │
│  Gazebo + ROS2 仿真 + 调参优化                        │
└─────────────────┬────────────────────────────────────┘
                  ▼
┌──────────────────────────────────────────────────────┐
│            Phase 6: 实机部署（2周）                   │
│  Jetson 部署 + 云台联调                               │
└──────────────────────────────────────────────────────┘
```

**总周期：约 14 周（不含实机部署约 10 周）**

---

## 核心参考资源

| 类型 | 名称 | 链接 |
|------|------|------|
| 📚 **比赛规则** | RM2025 规则手册 | onsite.com.cn |
| 📚 **最强开源** | 同济 SuperPower 自瞄 | RoboMaster 社区 |
| 📚 **最强开源** | 深大 RobotPilots 识别 | RoboMaster 社区 |
| 🛠️ **仿真框架** | rmoss_gazebo | github.com/robomaster-oss |
| 📖 **视觉教程** | 上海交大视觉培训 | github.com/sjtu-robomaster-team |
| 📖 **YOLOv8** | 官方文档 | docs.ultralytics.com |
| 📖 **卡尔曼滤波** | 交大培训资料 | sjtu-robomaster-team.github.io |
| 📖 **TensorRT** | 官方文档 | docs.nvidia.com/tensorrt |

---

## 面试/考核技巧

当学长问你某个问题时：
- **不要背答案**：理解原理比记住公式重要
- **画图说明**：坐标系、变换链、数据流
- **动手推导**：卡尔曼滤波公式要能自己推
- **代码理解**：读懂项目代码，比写新代码更重要
- **有自己的想法**：为什么选这个方法？有什么改进空间？

---

> 💡 **记住**：RM 视觉组考核的不是你用了多高端的算法，而是你能不能把一个东西从零做到稳定可用。
