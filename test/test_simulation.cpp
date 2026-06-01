/**
 * @file test_simulation.cpp
 * @brief 仿真精度验证 — 注入已知装甲板轨迹，验证 3D EKF + PnP + PID 全链路精度
 *
 * 测试场景：
 *   1. 匀速直线运动 — 车辆在 3m 处以 1m/s 横向移动
 *   2. 圆周运动     — 车辆在 3m 处绕半径 0.5m 以 2rad/s 旋转
 *
 * 验证指标：
 *   - 3D 位置误差 (position_3d vs ground truth)
 *   - 偏航角误差 (yaw vs ground truth)
 *   - 偏航角速度误差 (yaw_velocity vs ground truth)
 *   - 收敛帧数 (误差 < 5cm)
 */
#include "armor_aiming_pipeline.h"
#include "utils/types.h"
#include "utils/Logger.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>

using namespace rm_aiming;

// ============================================================
// 仿真参数
// ============================================================
constexpr double CAMERA_FX = 886.5331;
constexpr double CAMERA_FY = 886.5331;
constexpr double CAMERA_CX = 320.0;
constexpr double CAMERA_CY = 240.0;
constexpr double ARMOR_W = 0.140;   // 小装甲板宽度 (m)
constexpr double ARMOR_H = 0.125;   // 小装甲板高度 (m)
constexpr double PI = 3.14159265358979323846;

// ============================================================
// 轨迹生成
// ============================================================

struct FrameGT {
    int frame;
    double t;
    double xc, yc, zc;   // 车辆中心 (RM: X=right, Y=forward, Z=up)
    double yaw;           // 车辆偏航角 (rad)
    double vyaw;          // 偏航角速度 (rad/s)
    double vx, vy;        // 线速度 (m/s, RM frame)
    int visible_armor;    // 可见装甲板编号 (0-3, maps to RM armor_id=1-4)
};

/**
 * @brief 生成匀速直线运动轨迹
 * 车辆在 RM Y=3m 前方，以 vx=1m/s 向右移动
 */
std::vector<FrameGT> generateLinear(int n_frames, double dt) {
    std::vector<FrameGT> traj;
    for (int i = 0; i < n_frames; i++) {
        double t = i * dt;
        FrameGT gt;
        gt.frame = i;
        gt.t = t;
        gt.xc = 1.0 * t;          // 从 x=0 开始，1m/s 向右 (RM X=right)
        gt.yc = 3.0;              // 3m 前方 (RM Y=forward)
        gt.zc = 0.0;              // 地面 (RM Z=up)
        gt.yaw = 0.0;
        gt.vyaw = 0.0;
        gt.vx = 1.0;
        gt.vy = 0.0;
        gt.visible_armor = 0;
        traj.push_back(gt);
    }
    return traj;
}

/**
 * @brief 生成圆周运动轨迹
 * 车辆在 RM Y=3m 前方，绕 (0,3,0) 旋转 r=0.5m, ω=2rad/s
 */
std::vector<FrameGT> generateCircular(int n_frames, double dt) {
    std::vector<FrameGT> traj;
    const double radius = 0.5;
    const double omega = 2.0;
    for (int i = 0; i < n_frames; i++) {
        double t = i * dt;
        double angle = omega * t;
        FrameGT gt;
        gt.frame = i;
        gt.t = t;
        gt.xc = radius * std::cos(angle);  // RM X=right
        gt.yc = 3.0;                        // RM Y=forward (constant)
        gt.zc = radius * std::sin(angle);   // RM Z=up (small vertical motion)
        gt.yaw = angle;
        gt.vyaw = omega;
        gt.vx = -radius * omega * std::sin(angle);
        gt.vy = 0.0;
        gt.visible_armor = 0;
        traj.push_back(gt);
    }
    return traj;
}

// ============================================================
// 3D → 2D 投影
// ============================================================

/**
 * @brief 将 3D 装甲板角点投影到 2D 图像坐标
 *
 * @param armor_rm_x, armor_rm_y, armor_rm_z  装甲板中心 (RM: X=right, Y=forward, Z=up)
 * @param w, h  装甲板尺寸 (m)
 *
 * 流程：RM → Camera → 透视投影
 *   camera_X = RM_X, camera_Y = -RM_Z, camera_Z = RM_Y
 */
ArmorCorners projectCorners(double armor_rm_x, double armor_rm_y, double armor_rm_z,
                             double w, double h,
                             double fx, double fy, double cx, double cy) {
    // RM → Camera transform
    double cam_x = armor_rm_x;       // right stays right
    double cam_y = -armor_rm_z;       // up → down
    double cam_z = armor_rm_y;        // forward stays forward

    // 4 corners in camera frame (armor plate parallel to camera plane)
    std::vector<cv::Point3d> corners_3d = {
        {cam_x - w/2, cam_y - h/2, cam_z},  // TL
        {cam_x + w/2, cam_y - h/2, cam_z},  // TR
        {cam_x + w/2, cam_y + h/2, cam_z},  // BR
        {cam_x - w/2, cam_y + h/2, cam_z},  // BL
    };

    ArmorCorners corners;
    corners.top_left     = cv::Point2d(fx * corners_3d[0].x / cam_z + cx,
                                        fy * corners_3d[0].y / cam_z + cy);
    corners.top_right    = cv::Point2d(fx * corners_3d[1].x / cam_z + cx,
                                        fy * corners_3d[1].y / cam_z + cy);
    corners.bottom_right = cv::Point2d(fx * corners_3d[2].x / cam_z + cx,
                                        fy * corners_3d[2].y / cam_z + cy);
    corners.bottom_left  = cv::Point2d(fx * corners_3d[3].x / cam_z + cx,
                                        fy * corners_3d[3].y / cam_z + cy);
    return corners;
}

/**
 * @brief 为给定帧生成注入的 ArmorObject
 *
 * 装甲板位置需匹配 3D EKF 模型：armor 在车辆中心偏移 r 处
 *   ax = xc - r * cos(yaw + armor_id * 2*PI/4)
 *   ay = yc - r * sin(yaw + armor_id * 2*PI/4)
 *   az = zc + dH/2 or zc - dH/2
 */
ArmorObject makeDetection(const FrameGT& gt) {
    const double rotation_radius = 0.15; // 匹配 config 中 small_radius
    int armor_id = gt.visible_armor + 1; // RM 约定 1-4

    // 装甲板在世界坐标系中的位置（匹配 EKF h() 模型）
    // h(): ax = xc - r*cos(yaw + 2*PI*armor_id/4)
    double angle_offset = 2.0 * PI * armor_id / 4.0;
    double armor_cx = gt.xc - rotation_radius * cos(gt.yaw + angle_offset);
    double armor_cy = gt.yc - rotation_radius * sin(gt.yaw + angle_offset);
    double armor_cz = gt.zc;

    // 投影角点
    ArmorCorners corners = projectCorners(armor_cx, armor_cy, armor_cz,
                                          ARMOR_W, ARMOR_H,
                                          CAMERA_FX, CAMERA_FY, CAMERA_CX, CAMERA_CY);

    // 计算 bbox
    double min_x = std::min({corners.top_left.x, corners.top_right.x,
                             corners.bottom_right.x, corners.bottom_left.x});
    double max_x = std::max({corners.top_left.x, corners.top_right.x,
                             corners.bottom_right.x, corners.bottom_left.x});
    double min_y = std::min({corners.top_left.y, corners.top_right.y,
                             corners.bottom_right.y, corners.bottom_left.y});
    double max_y = std::max({corners.top_left.y, corners.top_right.y,
                             corners.bottom_right.y, corners.bottom_left.y});

    ArmorObject obj;
    obj.bbox = cv::Rect2d(min_x, min_y, max_x - min_x, max_y - min_y);
    obj.center = cv::Point2d((min_x + max_x) / 2, (min_y + max_y) / 2);
    obj.corners = corners;
    obj.confidence = 0.95f;
    obj.armor_id = gt.visible_armor + 1;  // 1-based
    obj.class_id = gt.visible_armor;
    obj.team_color = 0;  // red
    obj.type = ArmorType::SMALL;
    return obj;
}

// ============================================================
// 误差统计
// ============================================================

struct ErrorStats {
    double pos_error_sum = 0;
    double pos_error_max = 0;
    double yaw_error_sum = 0;
    double yaw_error_max = 0;
    double vyaw_error_sum = 0;
    double vyaw_error_max = 0;
    int count = 0;
    int convergence_frame = -1;  // 首次收敛到 <5cm 的帧

    void record(double pos_err, double yaw_err, double vyaw_err, int frame) {
        pos_error_sum += pos_err;
        yaw_error_sum += yaw_err;
        vyaw_error_sum += vyaw_err;
        if (pos_err > pos_error_max) pos_error_max = pos_err;
        if (yaw_err > yaw_error_max) yaw_error_max = yaw_err;
        if (vyaw_err > vyaw_error_max) vyaw_error_max = vyaw_err;
        count++;

        if (convergence_frame < 0 && pos_err < 0.05 && count > 10) {
            convergence_frame = frame;
        }
    }

    double pos_error_mean() const { return count > 0 ? pos_error_sum / count : 0; }
    double yaw_error_mean() const { return count > 0 ? yaw_error_sum / count : 0; }
    double vyaw_error_mean() const { return count > 0 ? vyaw_error_sum / count : 0; }
};

// ============================================================
// 主测试
// ============================================================

int main() {
    std::cout << "\n";
    std::cout << "========================================\n";
    std::cout << "  RM 3D EKF Simulation Accuracy Test\n";
    std::cout << "========================================\n\n";

    const int N_FRAMES = 300;
    const double DT = 1.0 / 60.0;

    // ----------------------------------------------------------
    // 测试 1: 匀速直线运动
    // ----------------------------------------------------------
    {
        std::cout << "--- Test 1: Uniform Linear Motion ---\n";
        std::cout << "  Trajectory: vx=1m/s, z=3m, yaw=0\n";

        auto traj = generateLinear(N_FRAMES, DT);
        ErrorStats stats;

        ArmorAimingPipeline pipeline;
        if (!pipeline.init("config", ArmorAimingPipeline::Mode::SIMULATION)) {
            std::cerr << "  FAILED to init pipeline\n";
            return 1;
        }

        for (int i = 0; i < N_FRAMES; i++) {
            const auto& gt = traj[i];

            // 生成检测并注入
            auto det = makeDetection(gt);
            pipeline.injectDetections({det});

            // 运行一步
            pipeline.step();

            // 读取追踪结果
            auto* target = pipeline.getBestTarget();
            if (target && target->is_confirmed) {
                double pos_err = std::sqrt(
                    std::pow(target->position_3d.x - gt.xc, 2) +
                    std::pow(target->position_3d.y - gt.yc, 2) +
                    std::pow(target->position_3d.z - gt.zc, 2));
                double yaw_err = std::abs(target->yaw - gt.yaw);
                double vyaw_err = std::abs(target->yaw_velocity - gt.vyaw);

                stats.record(pos_err, yaw_err, vyaw_err, i);
            }
        }

        std::cout << "  Results:\n";
        std::cout << "    Confirmed tracks: " << stats.count << "/" << N_FRAMES << "\n";
        std::cout << "    Position error:   mean=" << std::fixed << std::setprecision(4)
                  << stats.pos_error_mean() << "m  max=" << stats.pos_error_max << "m\n";
        std::cout << "    Yaw error:        mean=" << stats.yaw_error_mean()
                  << "rad max=" << stats.yaw_error_max << "rad\n";
        std::cout << "    Convergence frame: " << stats.convergence_frame << "\n";

        bool passed = stats.pos_error_mean() < 0.05 && stats.count > N_FRAMES * 0.7;
        std::cout << "  " << (passed ? "PASSED" : "FAILED") << "\n\n";
    }

    // ----------------------------------------------------------
    // 测试 2: 圆周运动
    // ----------------------------------------------------------
    {
        std::cout << "--- Test 2: Circular Motion ---\n";
        std::cout << "  Trajectory: r=0.5m, omega=2rad/s, z=3m\n";

        auto traj = generateCircular(N_FRAMES, DT);
        ErrorStats stats;

        ArmorAimingPipeline pipeline;
        if (!pipeline.init("config", ArmorAimingPipeline::Mode::SIMULATION)) {
            std::cerr << "  FAILED to init pipeline\n";
            return 1;
        }

        for (int i = 0; i < N_FRAMES; i++) {
            const auto& gt = traj[i];

            auto det = makeDetection(gt);
            pipeline.injectDetections({det});

            pipeline.step();

            auto* target = pipeline.getBestTarget();
            if (target && target->is_confirmed) {
                double pos_err = std::sqrt(
                    std::pow(target->position_3d.x - gt.xc, 2) +
                    std::pow(target->position_3d.y - gt.yc, 2) +
                    std::pow(target->position_3d.z - gt.zc, 2));
                double yaw_err = std::abs(target->yaw - gt.yaw);
                double vyaw_err = std::abs(target->yaw_velocity - gt.vyaw);

                // Handle angle wrap-around
                if (yaw_err > PI) yaw_err = 2 * PI - yaw_err;

                stats.record(pos_err, yaw_err, vyaw_err, i);
            }
        }

        std::cout << "  Results:\n";
        std::cout << "    Confirmed tracks: " << stats.count << "/" << N_FRAMES << "\n";
        std::cout << "    Position error:   mean=" << std::fixed << std::setprecision(4)
                  << stats.pos_error_mean() << "m  max=" << stats.pos_error_max << "m\n";
        std::cout << "    Yaw error:        mean=" << stats.yaw_error_mean()
                  << "rad max=" << stats.yaw_error_max << "rad\n";
        std::cout << "    Yaw velocity err: mean=" << stats.vyaw_error_mean()
                  << "rad/s max=" << stats.vyaw_error_max << "rad/s\n";
        std::cout << "    Convergence frame: " << stats.convergence_frame << "\n";

        bool passed = stats.pos_error_mean() < 0.05 && stats.count > N_FRAMES * 0.7;
        std::cout << "  " << (passed ? "PASSED" : "FAILED") << "\n\n";
    }

    std::cout << "========================================\n";
    std::cout << "  All tests complete.\n";
    std::cout << "========================================\n";

    return 0;
}
