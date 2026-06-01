# 项目优化方案

> 基于与同济SuperPower、rm_vision、华南理工RMVL等强队代码的对比分析
> 仅方案设计，不涉及代码修改

---

## 一、优先级路线图

```
P0 (必须优化)     P1 (建议优化)       P2 (选择性优化)
──────────────────────────────────────────────────
EKF 3D升级  ──→   PnP加速(IPPE)  ──→   MPC轨迹规划
自适应噪声   ──→   PCA角点精修    ──→   上下位机分工
运行时调参   ──→   Yaw暴力搜索    ──→   多路相机支持
              ──→   卡方一致性检验
```

---

## 二、P0 — 必须优化

### 2.1 EKF 升级：2D像素 → 3D世界坐标

**现状**：
- 6 维状态：`[x, y, vx, vy, ax, ay]`（像素坐标）
- 仅追踪单点在图像上的位置

**目标**（参考同济11维EKF）：
- 11 维状态：`[xc, vxc, yc, vyc, zc, vzc, yaw, vyaw, r, dL, dH]`
  - `(xc, yc, zc)`：敌方车辆旋转中心的世界坐标
  - `(vxc, vyc, vzc)`：对应速度
  - `yaw`：车辆朝向角
  - `vyaw`：旋转角速度
  - `r`：旋转半径（短轴）
  - `dL`：长轴与短轴半径差（4装甲板车辆矩形建模）
  - `dH`：上下装甲板高度差

**观测向量**：`[yaw, pitch, distance, angle]`（4维，从PnP解算结果转换）

**核心公式**——从旋转中心推算装甲板位置：
```
armor_x = center_x - r * cos(yaw + id * 2π/N)
armor_y = center_y - r * sin(yaw + id * 2π/N) 
armor_z = center_z + (id % 2 == 0 ? dH/2 : -dH/2)
```

**改动范围**：
- `tracking/ekf_tracker.h/.cpp`：重写状态维度和预测/更新函数
- `utils/types.h`：可能需扩展 TrackedTarget 成员
- `control/armor_solver.cpp`：需输出 yaw/pitch/distance 给 EKF 作为观测

**预期收益**：🔥🔥🔥 从追踪「图像上的点」升级为追踪「车辆的3D运动」，是质的飞跃。

---

### 2.2 自适应观测噪声

**现状**：固定噪声矩阵 R

**目标**：根据目标相对于相机的角度动态调整噪声

**设计**：
```cpp
// 当目标侧面朝向相机时（角度偏差大），距离观测的噪声自动增大
auto delta_angle = measured_yaw - predicted_yaw;
R_distance = log(|delta_angle| + 1) + base_R_distance;

// 当目标距离远时，角度噪声增大
R_angle = log(distance + 1) / 200 + base_R_angle;
```

**改动范围**：
- `tracking/ekf_tracker.cpp`：在 update 前动态构造 R 矩阵

**预期收益**：🔥🔥 侧面对敌时不会因为距离观测不准而发散

---

### 2.3 运行时调参系统

**现状**：改参数需要修改 YAML 文件后重新编译

**目标**：支持运行时热更新参数

**设计**：
```cpp
// 方案：文件监控 + 信号处理
// 1. 程序启动时加载 config/*.yaml
// 2. 监听 SIGUSR1 或文件变化
// 3. 收到信号后重新加载配置文件
// 4. 检测阈值、PID参数、装甲板尺寸等全部可运行时修改

// 或更简单：在 pipeline.step() 里每秒检查一次文件修改时间
if (file_timestamp_changed) reload_config();
```

**改动范围**：
- `main.cpp`：添加信号处理或文件监控逻辑
- `armor_aiming_pipeline.cpp`：添加 reloadConfigs() 方法

**预期收益**：✅ 现场调参不用重编，大幅提升调试效率

---

## 三、P1 — 建议优化

### 3.1 PnP 使用 IPPE 加速

**现状**：`cv::SOLVEPNP_ITERATIVE`

**目标**：`cv::SOLVEPNP_IPPE`

**设计**：
```cpp
// ITERATIVE: 迭代求解，一般需要 5-50 次迭代
// IPPE: 针对平面目标的解析解，一次计算
// 装甲板是典型的平面目标，IPPE 完全适用
cv::solvePnP(object_points, image_points, 
              camera_matrix, dist_coeffs,
              rvec, tvec, false, cv::SOLVEPNP_IPPE);
```

**改动范围**：
- `control/armor_solver.cpp`：改一行参数

**预期收益**：✅ PnP 耗时减少 30-50%，精度不变

---

### 3.2 Yaw 暴力搜索优化

**现状**：直接使用 PnP 输出的 yaw，存在平面目标旋转歧义

**目标**：在 `[-70°, +70°]` 范围内搜索重投影误差最小的 yaw

**设计**：
```cpp
// PnP 对平面目标存在 yaw 模糊性（前后镜像对称）
// 暴力搜索解决：对每个候选 yaw，计算 4 角点的重投影误差
double best_yaw = pnp_yaw;
double min_error = INF;
for (int i = -70; i <= 70; i++) {
    double candidate = pnp_yaw + i * DEG2RAD;
    double error = computeReprojectionError(armor, candidate);
    if (error < min_error) { min_error = error; best_yaw = candidate; }
}
```

**改动范围**：
- `control/armor_solver.cpp`：添加 optimizeYaw() 函数

**预期收益**：✅ PnP 解算的 yaw 方向更准确

---

### 3.3 PCA 角点精校正

**现状**：YOLOv8-Pose 直接输出角点，精度已不错

**可选优化**：在中南 FYT 思路基础上，对 YOLO 输出的角点做亚像素精修

**设计**：
```cpp
// 在 YOLO 粗定位的角点周围 ROI 内：
// 1. 计算加权质心
// 2. PCA 求主方向
// 3. 沿方向搜索边缘跳变点
// 4. 多线采样取均值
cv::cornerSubPix(gray_img, corners, winSize, zeroZone, criteria);
```

**改动范围**：
- `detection/yolo_detector.cpp`：后处理中添加角点精修步骤

**预期收益**：✅ 角点精度提升到亚像素级，PnP 更准

---

### 3.4 卡方一致性检验（NIS/NEES）

**现状**：EKF 发散时无检测机制

**目标**：用 NIS（归一化新息平方）检测 EKF 是否发散

**设计**：
```cpp
// 每帧计算 NIS = z^T * S^-1 * z （新息加权平方和）
// 卡方分布检查：自由度=4 (观测维数)，置信水平=95%
// 滑动窗口统计最近 N 次 NIS 超限率
// 超限率 > 阈值 → 重置 EKF 为初始状态
```

**改动范围**：
- `tracking/ekf_tracker.cpp`：添加 NIS 计算和发散检测

**预期收益**：✅ EKF 发散时自动恢复，不会一直跟丢

---

## 四、P2 — 选择性优化

### 4.1 MPC 轨迹规划（参考同济）

**设计**：
- 将自瞄问题建模为轨迹跟踪问题
- 预测目标未来 N 步的 yaw/pitch 轨迹
- 用 TinyMPC 求解最优云台控制序列
- 结合射击时机决策（提前子弹飞行时间做预判）

**难度**：高，需引入 TinyMPC 依赖

---

### 4.2 上下位机分工（参考南理 RMCS）

**设计**：
- 上位机（你的工控机/Jetson）：只做检测 + 3D 解算
- 下位机（C板/STM32）：做 EKF 追踪 + PID 控制
- 上位机下发 `[目标ID, yaw, pitch, distance]` 即可

**优势**：降低上位机负载，让 GPU 专注推理

---

### 4.3 多路相机支持（哨兵用）

**设计**：
- 参考同济 `MultiThreadDetector` + `ThreadSafeQueue`
- 主线程采图 → 推入队列 → 工作线程推理
- 队列满时丢弃旧帧保证实时性

---

## 五、实施顺序建议

```
第一阶段（P0，2-3天）
├── EKF 3D升级 + 自适应噪声
├── 运行时调参
└── 测试验证（单元测试 + 仿真测试）

第二阶段（P1，1-2天）
├── IPPE加速
├── Yaw暴力搜索
├── 卡方检验
└── 集成测试

第三阶段（P2，弹性）
├── PCA角点精修（可选）
├── MPC轨迹规划（长远）
└── 多路相机（哨兵时再做）
```

---

## 六、预计收益汇总

| 优化项 | 预计收益 | 代码改动量 |
|:------|:--------|:---------:|
| EKF 3D升级 | 🔥🔥🔥 追踪质变 | ~300行 |
| 自适应噪声 | 🔥🔥 侧面对敌不丢 | ~50行 |
| 运行时调参 | ✅ 调试效率翻倍 | ~80行 |
| IPPE PnP | ✅ 快30-50% | 1行 |
| Yaw搜索 | ✅ 角度更准 | ~60行 |
| 卡方检验 | ✅ 自动恢复 | ~40行 |
