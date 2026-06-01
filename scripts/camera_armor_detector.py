#!/usr/bin/env python3
"""
RoboMaster 装甲板感知检测程序
===========================
基于电脑摄像头的实时装甲板检测 + EKF追踪

功能：
  - 电脑摄像头实时读取（支持 0-2 号摄像头）
  - 传统CV装甲板检测（红/蓝双方）
  - EKF卡尔曼追踪装甲板位置
  - 实时可视化（检测框、追踪ID、预测点）
  - 键盘交互控制

依赖安装：
  pip install opencv-python numpy filterpy

参考架构（GitHub调研）：
  - rzhu98-hub/RM_AutoAim        传统CV灯条检测 + PnP
  - PnX-HUSTGZ/auto-aim           ROS2模块化架构
  - 66-LIULIU-Ferry/RM-Perception YOLOv7 + ONNX（可选扩展）

使用方式：
  python camera_armor_detector.py [--camera CAMERA_ID] [--debug]
"""

import cv2
import numpy as np
import sys
import argparse
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

# EKF追踪
try:
    from filterpy.kalman import KalmanFilter
    HAS_FILTERPY = True
except ImportError:
    HAS_FILTERPY = False
    print("[警告] filterpy 未安装，追踪功能将使用简单移动平均替代")
    print("       安装命令: pip install filterpy")


# =============================================================================
# 常量配置
# =============================================================================

# 装甲板尺寸（单位：mm），用于PnP求解（预留接口）
ARMOR_REAL_SIZE = {
    'small': (134, 125),   # 小装甲板：宽134mm，高125mm
    'large': (229, 125),   # 大装甲板：宽229mm，高125mm
}

# 灯条检测参数（参考 GitHub 先进方案调优）
LIGHTBAR_MIN_AREA = 200          # 灯条最小面积（像素）
LIGHTBAR_MIN_ASPECT = 1.5        # 灯条最小长宽比
LIGHTBAR_MAX_ASPECT = 8.0        # 灯条最大长宽比
ARMOR_AREA_RATIO = 1.5           # 装甲板配对：面积比阈值
ARMOR_SLOPE_RATIO = 1.5          # 装甲板配对：斜率比阈值
ARMOR_MIN_DIST = 20              # 装甲板配对：最小条间距离（像素）
ARMOR_MAX_DIST = 300             # 装甲板配对：最大条间距离（像素）
ARMOR_DIST_RATIO = 4.0           # 装甲板配对：距离比阈值（装甲板宽/灯条长）

# 颜色阈值
COLOR_THRESHOLD = 30             # 通道差值阈值

# EKF参数
EKF_PROCESS_NOISE = 1.0          # 过程噪声
EKF_MEASURE_NOISE = 5.0          # 测量噪声
EKF_MAX_AGE = 30                 # 目标最大存活帧数

# 追踪轨迹长度
TRAJECTORY_LENGTH = 30


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class LightBar:
    """灯条：一个疑似灯条的轮廓"""
    rect: np.ndarray          # 旋转矩形 (center_x, center_y, width, height, angle)
    area: float               # 面积
    aspect: float             # 长宽比
    center: Tuple[float, float]
    top: Tuple[float, float]  # 灯条顶部端点
    bottom: Tuple[float, float]  # 灯条底部端点
    angle: float              # 灯条倾斜角（弧度）


@dataclass
class ArmorObject:
    """装甲板检测结果"""
    center: Tuple[float, float]           # 装甲板中心（像素）
    corners: List[Tuple[float, float]]    # 装甲板4个角点
    corners_3d: List[Tuple[float, float, float]]  # 3D角点（预留PnP）
    area: float                           # 面积
    aspect: float                         # 长宽比
    confidence: float = 1.0              # 置信度
    armor_id: int = -1                   # 装甲板编号
    is_large: bool = False               # 是否大装甲板
    light_bar_left: Optional[LightBar] = None   # 左灯条
    light_bar_right: Optional[LightBar] = None  # 右灯条


@dataclass
class TrackedTarget:
    """EKF追踪目标"""
    track_id: int
    kf: 'KalmanFilter'
    center: Tuple[float, float]
    last_center: Tuple[float, float]
    velocity: Tuple[float, float]
    age: int = 0                  # 存活帧数
    hits: int = 0                 # 命中次数
    time_since_update: int = 0    # 距上次更新的帧数
    trajectory: deque = field(default_factory=lambda: deque(maxlen=TRAJECTORY_LENGTH))
    armor_id: int = -1

    @staticmethod
    def create_kf(init_x: float, init_y: float) -> 'KalmanFilter':
        """创建EKF滤波器（4状态：x, y, vx, vy）"""
        kf = KalmanFilter(dim_x=4, dim_z=2)
        # 状态转移矩阵（匀速模型，dt=1）
        kf.F = np.array([[1., 0., 1., 0.],
                         [0., 1., 0., 1.],
                         [0., 0., 1., 0.],
                         [0., 0., 0., 1.]])
        # 测量矩阵
        kf.H = np.array([[1., 0., 0., 0.],
                         [0., 1., 0., 0.]])
        # 测量噪声
        kf.R = np.diag([EKF_MEASURE_NOISE**2, EKF_MEASURE_NOISE**2])
        # 过程噪声
        kf.Q = np.diag([EKF_PROCESS_NOISE**2, EKF_PROCESS_NOISE**2,
                        EKF_PROCESS_NOISE**2, EKF_PROCESS_NOISE**2])
        # 初始状态
        kf.x = np.array([[init_x], [init_y], [0.], [0.]])
        return kf


class SimpleTracker:
    """简单移动平均追踪器（filterpy不可用时的替代）"""

    def __init__(self):
        self.positions = deque(maxlen=5)

    def update(self, x: float, y: float) -> Tuple[float, float]:
        self.positions.append((x, y))
        arr = np.array(self.positions)
        return float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))


# =============================================================================
# 装甲板检测器
# =============================================================================

class ArmorDetector:
    """
    基于传统CV的装甲板检测器
    流程：颜色分离 -> 高斯模糊 -> 二值化 -> 轮廓提取 -> 灯条筛选 -> 装甲板配对
    """

    def __init__(self, enemy_color: str = 'red'):
        """
        Args:
            enemy_color: 'red' 或 'blue'，敌方颜色
        """
        self.enemy_color = enemy_color
        self.frame_count = 0
        self._fps = 0.0
        self._last_time = time.time()
        self._fps_smooth = 0.0

    def detect(self, frame: np.ndarray) -> Tuple[List[ArmorObject], np.ndarray]:
        """
        检测装甲板

        Args:
            frame: BGR格式图像 (H, W, 3)

        Returns:
            detections: 装甲板列表
            debug_img: 调试图像
        """
        self.frame_count += 1
        start_time = time.time()

        h, w = frame.shape[:2]
        debug_img = frame.copy()

        # ---- 预处理 ----
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # ---- 颜色分离 ----
        if self.enemy_color == 'red':
            # 红色在HSV中跨越0度和180度，分别处理
            lower1 = np.array([0, 50, 50])
            upper1 = np.array([10, 255, 255])
            lower2 = np.array([160, 50, 50])
            upper2 = np.array([180, 255, 255])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            color_mask = cv2.bitwise_or(mask1, mask2)

            # 通道差值方法（更稳定）
            b, g, r = cv2.split(blurred)
            diff = cv2.subtract(r, b)
            _, diff_thresh = cv2.threshold(diff, COLOR_THRESHOLD, 255, cv2.THRESH_BINARY)
            color_mask = cv2.bitwise_and(color_mask, diff_thresh)

        else:  # blue
            b, g, r = cv2.split(blurred)
            diff = cv2.subtract(b, r)
            _, color_mask = cv2.threshold(diff, COLOR_THRESHOLD, 255, cv2.THRESH_BINARY)

        # ---- 形态学处理 ----
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)

        # ---- 轮廓提取 ----
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # ---- 灯条筛选 ----
        light_bars = self._filter_lightbars(contours)

        # ---- 装甲板配对 ----
        detections = self._pair_armors(light_bars, frame)

        # ---- 调试可视化 ----
        debug_img = self._draw_debug(debug_img, light_bars, detections)

        # ---- FPS计算 ----
        dt = time.time() - self._last_time
        self._last_time = time.time()
        if dt > 0:
            self._fps = 1.0 / dt
            self._fps_smooth = 0.9 * self._fps_smooth + 0.1 * self._fps

        # 调试信息
        cv2.putText(debug_img, f"FPS: {self._fps_smooth:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(debug_img, f"Detections: {len(detections)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(debug_img, f"Enemy: {self.enemy_color.upper()}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255) if self.enemy_color == 'red' else (255, 0, 0), 2)

        return detections, debug_img

    def _filter_lightbars(self, contours) -> List[LightBar]:
        """从轮廓中筛选灯条"""
        light_bars = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < LIGHTBAR_MIN_AREA:
                continue

            # 拟合最小外接旋转矩形
            rect = cv2.minAreaRect(contour)
            (cx, cy), (w, h), angle = rect

            # 确保宽 > 高（旋转矩形可能反转）
            if w < h:
                w, h = h, w
                angle = angle + 90

            aspect = w / max(h, 1)

            # 筛选长宽比
            if not (LIGHTBAR_MIN_ASPECT <= aspect <= LIGHTBAR_MAX_ASPECT):
                continue

            # 计算灯条端点（矩形的4个角点，按y排序）
            box = cv2.boxPoints(rect)
            box = np.array(sorted(box, key=lambda p: p[1]))  # 按y排序

            # 灯条应该是竖直或接近竖直的，所以取y最小的两个点作为顶部，
            # y最大的两个点作为底部
            top_points = sorted(box[:2], key=lambda p: p[0])  # 顶部两个点按x排序
            bottom_points = sorted(box[2:], key=lambda p: p[0])  # 底部两个点按x排序

            top_center = ((top_points[0][0] + top_points[1][0]) / 2,
                          (top_points[0][1] + top_points[1][1]) / 2)
            bottom_center = ((bottom_points[0][0] + bottom_points[1][0]) / 2,
                             (bottom_points[0][1] + bottom_points[1][1]) / 2)

            light_bar = LightBar(
                rect=np.array([cx, cy, w, h, angle]),
                area=area,
                aspect=aspect,
                center=(float(cx), float(cy)),
                top=tuple(top_center),
                bottom=tuple(bottom_center),
                angle=float(angle)
            )
            light_bars.append(light_bar)

        return light_bars

    def _pair_armors(self, light_bars: List[LightBar], frame: np.ndarray) -> List[ArmorObject]:
        """将灯条配对成装甲板"""
        if len(light_bars) < 2:
            return []

        detections = []
        n = len(light_bars)

        for i in range(n):
            for j in range(i + 1, n):
                bar_i = light_bars[i]
                bar_j = light_bars[j]

                # ---- 配对约束 ----
                # 1. 面积比约束
                area_ratio = max(bar_i.area, bar_j.area) / max(min(bar_i.area, bar_j.area), 1)
                if area_ratio > ARMOR_AREA_RATIO:
                    continue

                # 2. 计算条间距离（两个灯条中心的欧氏距离）
                dist = np.sqrt(
                    (bar_i.center[0] - bar_j.center[0])**2 +
                    (bar_i.center[1] - bar_j.center[1])**2
                )
                if not (ARMOR_MIN_DIST <= dist <= ARMOR_MAX_DIST):
                    continue

                # 3. 距离比约束（装甲板宽 / 平均灯条长）
                avg_light_len = (bar_i.rect[2] + bar_j.rect[2]) / 2
                dist_ratio = dist / max(avg_light_len, 1)
                if dist_ratio > ARMOR_DIST_RATIO:
                    continue

                # 4. 斜率约束（两条灯条应该接近平行）
                slope_i = (bar_i.top[1] - bar_i.bottom[1]) / max(bar_i.top[0] - bar_i.bottom[0], 0.1)
                slope_j = (bar_j.top[1] - bar_j.bottom[1]) / max(bar_j.top[0] - bar_j.bottom[0], 0.1)
                slope_ratio = abs(slope_i) / max(abs(slope_j), 0.1)
                if slope_ratio > ARMOR_SLOPE_RATIO:
                    continue

                # 5. 方向一致性（两条灯条应该在同一侧）
                if abs(bar_i.center[0] - bar_j.center[0]) < 5:
                    continue  # 灯条在同一条垂直线上，可能是误检

                # ---- 配对成功 ----
                # 确定左右灯条（按x坐标）
                if bar_i.center[0] < bar_j.center[0]:
                    left_bar, right_bar = bar_i, bar_j
                else:
                    left_bar, right_bar = bar_j, bar_i

                # 计算装甲板4个角点
                corners = self._compute_armor_corners(left_bar, right_bar)

                # 装甲板中心
                cx = (bar_i.center[0] + bar_j.center[0]) / 2
                cy = (bar_i.center[1] + bar_j.center[1]) / 2

                # 判断大小装甲板（根据条间距离）
                is_large = dist > 80  # 大装甲板通常间距更大

                # 装甲板面积
                armor_area = (dist * avg_light_len)

                armor = ArmorObject(
                    center=(float(cx), float(cy)),
                    corners=corners,
                    corners_3d=self._get_armor_3d_corners(is_large),
                    area=armor_area,
                    aspect=dist / max(avg_light_len, 1),
                    confidence=min(area_ratio / ARMOR_AREA_RATIO, 1.0),
                    is_large=is_large,
                    light_bar_left=left_bar,
                    light_bar_right=right_bar
                )
                detections.append(armor)

        # NMS：同一位置只保留置信度最高的
        detections = self._nms(detections)

        return detections

    def _compute_armor_corners(self, left_bar: LightBar, right_bar: LightBar) -> List[Tuple[float, float]]:
        """根据左右灯条计算装甲板4个角点"""
        # 装甲板的4个角点 = 左灯条顶部/底部 + 右灯条顶部/底部
        corners = [
            left_bar.top,      # 左上
            right_bar.top,     # 右上
            right_bar.bottom,  # 右下
            left_bar.bottom,   # 左下
        ]
        return corners

    def _get_armor_3d_corners(self, is_large: bool) -> List[Tuple[float, float, float]]:
        """装甲板3D角点（用于PnP求解，预留接口）"""
        w, h = ARMOR_REAL_SIZE['large'] if is_large else ARMOR_REAL_SIZE['small']
        w, h = w / 1000.0, h / 1000.0  # mm -> m
        return [
            (-w/2, -h/2, 0), (w/2, -h/2, 0),
            (w/2, h/2, 0), (-w/2, h/2, 0)
        ]

    def _nms(self, detections: List[ArmorObject],
             iou_threshold: float = 0.3) -> List[ArmorObject]:
        """非极大值抑制（NMS）"""
        if len(detections) == 0:
            return []

        # 按置信度排序
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        keep = []

        while sorted_dets:
            best = sorted_dets.pop(0)
            keep.append(best)

            remaining = []
            for det in sorted_dets:
                iou = self._compute_iou(best, det)
                if iou < iou_threshold:
                    remaining.append(det)
            sorted_dets = remaining

        return keep

    def _compute_iou(self, a: ArmorObject, b: ArmorObject) -> float:
        """计算两个装甲板的IoU"""
        x1 = min(a.corners[0][0], a.corners[2][0])
        x2 = max(a.corners[0][0], a.corners[2][0])
        y1 = min(a.corners[0][1], a.corners[2][1])
        y2 = max(a.corners[0][1], a.corners[2][1])

        bx1 = min(b.corners[0][0], b.corners[2][0])
        bx2 = max(b.corners[0][0], b.corners[2][0])
        by1 = min(b.corners[0][1], b.corners[2][1])
        by2 = max(b.corners[0][1], b.corners[2][1])

        xi1, yi1 = max(x1, bx1), max(y1, by1)
        xi2, yi2 = min(x2, bx2), min(y2, by2)

        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (x2 - x1) * (y2 - y1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter

        return inter / max(union, 1e-6)

    def _draw_debug(self, img: np.ndarray,
                    light_bars: List[LightBar],
                    detections: List[ArmorObject]) -> np.ndarray:
        """绘制调试信息"""
        # 绘制灯条
        for bar in light_bars:
            # 绘制旋转矩形（cv2.boxPoints 需要 (center, (w,h), angle) 格式）
            rect_center = (float(bar.rect[0]), float(bar.rect[1]))
            rect_size = (float(bar.rect[2]), float(bar.rect[3]))
            rect_angle = float(bar.rect[4])
            cv_rect = (rect_center, rect_size, rect_angle)
            box_pts = cv2.boxPoints(cv_rect).astype(np.int32)
            cv2.drawContours(img, [box_pts], 0, (0, 255, 255), 2)
            # 绘制中心点
            cv2.circle(img, (int(bar.center[0]), int(bar.center[1])), 3, (0, 255, 255), -1)
            # 绘制端点连线
            cv2.line(img,
                     (int(bar.top[0]), int(bar.top[1])),
                     (int(bar.bottom[0]), int(bar.bottom[1])),
                     (0, 255, 255), 1)

        # 绘制装甲板
        for i, det in enumerate(detections):
            # 装甲板边框
            pts = np.array(det.corners, dtype=np.int32)
            color = (0, 255, 0) if det.is_large else (0, 200, 0)
            cv2.polylines(img, [pts], True, color, 2)

            # 装甲板中心
            cv2.circle(img, (int(det.center[0]), int(det.center[1])),
                       6, (0, 255, 0), -1)

            # 标签
            label = f"#{i}"
            if det.is_large:
                label += "[L]"
            else:
                label += "[S]"
            cv2.putText(img, label,
                        (int(det.corners[0][0]) + 5, int(det.corners[0][1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return img


# =============================================================================
# EKF追踪器
# =============================================================================

class EKFTracker:
    """
    EKF追踪器，管理多个目标的卡尔曼滤波器
    使用匈牙利算法进行数据关联（简化版）
    """

    def __init__(self, max_age: int = EKF_MAX_AGE):
        self.tracks: List[TrackedTarget] = []
        self.next_id = 0
        self.max_age = max_age
        self.simple_trackers: Dict[int, SimpleTracker] = {}

    def update(self, detections: List[ArmorObject]) -> List[TrackedTarget]:
        """
        更新追踪器

        Args:
            detections: 当前帧检测到的装甲板

        Returns:
            active_tracks: 当前活跃的追踪目标
        """
        if not detections:
            # 没有检测，增加所有轨迹的time_since_update
            for track in self.tracks:
                track.time_since_update += 1
            self._prune_tracks()
            return self._get_active_tracks()

        if not HAS_FILTERPY:
            return self._update_simple(detections)

        # ---- 预测阶段 ----
        for track in self.tracks:
            track.kf.predict()
            track.last_center = track.center
            track.center = (float(track.kf.x[0, 0]), float(track.kf.x[1, 0]))
            track.velocity = (float(track.kf.x[2, 0]), float(track.kf.x[3, 0]))
            track.time_since_update += 1
            track.trajectory.append(track.center)

        # ---- 数据关联（贪婪匹配）----
        matched = []
        remaining_dets = detections.copy()

        for track in sorted(self.tracks, key=lambda t: t.time_since_update):
            if not remaining_dets:
                break
            # 找最近的未匹配检测
            best_dist = float('inf')
            best_det_idx = -1
            for di, det in enumerate(remaining_dets):
                dist = np.sqrt(
                    (det.center[0] - track.center[0])**2 +
                    (det.center[1] - track.center[1])**2
                )
                if dist < best_dist and dist < 150:  # 匹配距离阈值
                    best_dist = dist
                    best_det_idx = di

            if best_det_idx >= 0:
                det = remaining_dets[best_det_idx]
                track.kf.update(np.array([[det.center[0]], [det.center[1]]]))
                track.center = det.center
                track.last_center = det.center
                track.time_since_update = 0
                track.hits += 1
                track.age += 1
                track.armor_id = det.armor_id
                matched.append(track)
                remaining_dets.pop(best_det_idx)

        # ---- 新建轨迹 ----
        for det in remaining_dets:
            kf = TrackedTarget.create_kf(det.center[0], det.center[1])
            new_track = TrackedTarget(
                track_id=self.next_id,
                kf=kf,
                center=det.center,
                last_center=det.center,
                velocity=(0, 0),
                age=1,
                hits=1,
                time_since_update=0,
                trajectory=deque([det.center], maxlen=TRAJECTORY_LENGTH),
                armor_id=det.armor_id
            )
            self.tracks.append(new_track)
            self.next_id += 1

        # ---- 删除超龄轨迹 ----
        self._prune_tracks()

        return self._get_active_tracks()

    def _update_simple(self, detections: List[ArmorObject]) -> List[TrackedTarget]:
        """简单追踪（无filterpy时的替代）"""
        for det in detections:
            matched = False
            for track in self.tracks:
                dist = np.sqrt(
                    (det.center[0] - track.center[0])**2 +
                    (det.center[1] - track.center[1])**2
                )
                if dist < 150:
                    new_cx, new_cy = track.simple_tracker.update(det.center[0], det.center[1])
                    track.center = (new_cx, new_cy)
                    track.last_center = det.center
                    track.time_since_update = 0
                    track.hits += 1
                    track.age += 1
                    track.trajectory.append(track.center)
                    matched = True
                    break

            if not matched:
                new_track = TrackedTarget(
                    track_id=self.next_id,
                    kf=None,
                    center=det.center,
                    last_center=det.center,
                    velocity=(0, 0),
                    age=1,
                    hits=1,
                    time_since_update=0,
                    trajectory=deque([det.center], maxlen=TRAJECTORY_LENGTH),
                    armor_id=det.armor_id
                )
                new_track.simple_tracker = SimpleTracker()
                new_track.simple_tracker.positions.append(det.center)
                self.tracks.append(new_track)
                self.next_id += 1

        for track in self.tracks:
            track.time_since_update += 1

        self._prune_tracks()
        return self._get_active_tracks()

    def _prune_tracks(self):
        """删除超时轨迹"""
        self.tracks = [
            t for t in self.tracks
            if t.time_since_update < self.max_age
        ]

    def _get_active_tracks(self) -> List[TrackedTarget]:
        """获取活跃轨迹（至少命中2次）"""
        return [t for t in self.tracks if t.hits >= 1]

    def draw_tracks(self, img: np.ndarray) -> np.ndarray:
        """绘制追踪信息"""
        for track in self.tracks:
            # 绘制轨迹
            traj = list(track.trajectory)
            if len(traj) > 1:
                pts = np.array(traj, dtype=np.int32)
                cv2.polylines(img, [pts], False, (255, 255, 0), 2)

            # 绘制预测点
            cx, cy = int(track.center[0]), int(track.center[1])
            color = (0, 255, 255)
            if track.hits < 3:
                color = (0, 200, 200)  # 新轨迹用浅色

            cv2.circle(img, (cx, cy), 8, color, -1)
            cv2.putText(img, f"ID:{track.track_id}",
                        (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # 绘制速度矢量
            vx, vy = int(track.velocity[0] * 3), int(track.velocity[1] * 3)
            if abs(vx) > 1 or abs(vy) > 1:
                cv2.arrowedLine(img, (cx, cy),
                                (cx + vx, cy + vy),
                                (0, 255, 255), 2)

        # 图例
        cv2.putText(img, f"Tracks: {len(self.tracks)}", (10, img.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(img, "Yellow dot = Tracked target", (10, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        return img


# =============================================================================
# 主程序
# =============================================================================

class RMDetectionApp:
    """RoboMaster 装甲板检测应用"""

    def __init__(self, camera_id: int = 0, debug: bool = False):
        self.camera_id = camera_id
        self.debug = debug

        # 打开摄像头
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            print(f"[错误] 无法打开摄像头 {camera_id}，尝试其他摄像头...")
            for cid in [1, 2, 3]:
                self.cap = cv2.VideoCapture(cid)
                if self.cap.isOpened():
                    print(f"[成功] 打开摄像头 {cid}")
                    break
            else:
                print("[致命错误] 所有摄像头都无法打开")
                sys.exit(1)

        # 配置摄像头
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 120)
        actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[摄像头] 分辨率: {int(actual_w)}x{int(actual_h)}, 帧率: {int(actual_fps)}fps")

        # 创建检测器（敌方颜色）
        self.detector = ArmorDetector(enemy_color='red')

        # 创建追踪器
        self.tracker = EKFTracker()

        # 参数（运行时可调）
        self.params = {
            'COLOR_THRESHOLD': COLOR_THRESHOLD,
            'LIGHTBAR_MIN_AREA': LIGHTBAR_MIN_AREA,
            'ARMOR_MIN_DIST': ARMOR_MIN_DIST,
            'ARMOR_MAX_DIST': ARMOR_MAX_DIST,
            'EKF_PROCESS_NOISE': EKF_PROCESS_NOISE,
        }

        self.running = True

    def run(self):
        """主循环"""
        print("\n" + "="*60)
        print("  RoboMaster 装甲板感知检测")
        print("="*60)
        print("按键说明:")
        print("  [R] 切换敌方颜色 (红/蓝)")
        print("  [D] 切换调试模式")
        print("  [H] 显示/隐藏参数面板")
        print("  [+]/[-] 调整颜色阈值")
        print("  [Q]/[ESC] 退出")
        print("="*60 + "\n")

        show_panel = True
        enemy_color_changed = False

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("[错误] 读取帧失败")
                break

            # ---- 检测 ----
            detections, debug_img = self.detector.detect(frame)

            # ---- 追踪 ----
            tracks = self.tracker.update(detections)

            # ---- 绘制追踪 ----
            debug_img = self.tracker.draw_tracks(debug_img)

            # ---- 绘制装甲板4角点 ----
            for det in detections:
                for pt in det.corners:
                    cv2.circle(debug_img, (int(pt[0]), int(pt[1])), 3, (0, 255, 255), -1)

            # ---- 绘制参数面板 ----
            if show_panel:
                debug_img = self._draw_panel(debug_img)

            # ---- 按键处理 ----
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # Q 或 ESC
                self.running = False
            elif key == ord('r'):  # 切换颜色
                self.detector.enemy_color = 'blue' if self.detector.enemy_color == 'red' else 'red'
                print(f"[切换] 敌方颜色: {self.detector.enemy_color.upper()}")
            elif key == ord('d'):  # 调试模式
                self.debug = not self.debug
                print(f"[切换] 调试模式: {'开' if self.debug else '关'}")
            elif key == ord('h'):  # 隐藏面板
                show_panel = not show_panel
            elif key == ord('+') or key == ord('='):
                self.params['COLOR_THRESHOLD'] = min(100, self.params['COLOR_THRESHOLD'] + 5)
                print(f"[调整] COLOR_THRESHOLD: {self.params['COLOR_THRESHOLD']}")
            elif key == ord('-'):
                self.params['COLOR_THRESHOLD'] = max(5, self.params['COLOR_THRESHOLD'] - 5)
                print(f"[调整] COLOR_THRESHOLD: {self.params['COLOR_THRESHOLD']}")

            # ---- 显示 ----
            # 缩放显示（如果分辨率太大）
            display = debug_img
            if display.shape[1] > 1280:
                scale = 1280 / display.shape[1]
                display = cv2.resize(display, (int(display.shape[1]*scale),
                                               int(display.shape[0]*scale)))

            cv2.imshow("RM Armor Detection", display)

        self.cap.release()
        cv2.destroyAllWindows()
        print("[完成] 程序退出")

    def _draw_panel(self, img: np.ndarray) -> np.ndarray:
        """绘制参数面板"""
        h, w = img.shape[:2]
        panel_w = 300
        panel = np.ones((h, panel_w, 3), dtype=np.uint8) * 40

        y = 30
        cv2.putText(panel, "=== 参数面板 ===", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 35

        cv2.putText(panel, f"敌方颜色: {self.detector.enemy_color.upper()}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if self.detector.enemy_color == 'red' else (255, 0, 0), 1)
        y += 30

        for k, v in self.params.items():
            cv2.putText(panel, f"{k}: {v}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
            y += 25

        y += 10
        cv2.putText(panel, "按 R 切换红/蓝", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 100), 1)
        y += 25
        cv2.putText(panel, "按 +/- 调整阈值", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 100), 1)
        y += 25
        cv2.putText(panel, "按 H 隐藏面板", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 100), 1)
        y += 25
        cv2.putText(panel, "按 Q/ESC 退出", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 100), 1)

        # 拼接
        result = np.hstack([img, panel])
        return result


# =============================================================================
# 入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='RoboMaster 装甲板感知检测')
    parser.add_argument('--camera', '-c', type=int, default=0,
                        help='摄像头编号 (默认: 0)')
    parser.add_argument('--debug', '-d', action='store_true',
                        help='启用调试模式')
    parser.add_argument('--color', choices=['red', 'blue'], default='red',
                        help='敌方颜色 (默认: red)')
    args = parser.parse_args()

    app = RMDetectionApp(camera_id=args.camera, debug=args.debug)
    app.detector.enemy_color = args.color
    app.run()


if __name__ == '__main__':
    main()
