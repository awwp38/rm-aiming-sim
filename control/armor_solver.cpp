/**
 * @file armor_solver.cpp
 * @brief Armor solver implementation
 */
#include "control/armor_solver.h"
#include "utils/Logger.h"
#include <cmath>

namespace rm_aiming {

ArmorSolver::ArmorSolver() {
    cam_offset_ = cv::Point3f(0, 0, 0);
    initArmorModels();
}

void ArmorSolver::initArmorModels() {
    // Small armor: 140mm x 125mm
    // 3D coordinates in armor frame (Z pointing outward)
    // Center at origin, front face at Z=0
    float w_half = 0.070f;  // half width
    float h_half = 0.0625f; // half height

    small_armor_points_ = {
        cv::Point3f(-w_half, -h_half, 0),  // TL
        cv::Point3f( w_half, -h_half, 0),  // TR
        cv::Point3f( w_half,  h_half, 0),  // BR
        cv::Point3f(-w_half,  h_half, 0)   // BL
    };

    // Large armor: 230mm x 125mm
    w_half = 0.115f;
    large_armor_points_ = {
        cv::Point3f(-w_half, -h_half, 0),
        cv::Point3f( w_half, -h_half, 0),
        cv::Point3f( w_half,  h_half, 0),
        cv::Point3f(-w_half,  h_half, 0)
    };
}

const std::vector<cv::Point3f>& ArmorSolver::getArmorPoints(ArmorType type) {
    switch (type) {
        case ArmorType::LARGE:
            return large_armor_points_;
        default:
            return small_armor_points_;
    }
}

void ArmorSolver::configure(const ControlConfig& config) {
    config_ = config;

    intrinsics_.fx = config.fx;
    intrinsics_.fy = config.fy;
    intrinsics_.cx = config.cx;
    intrinsics_.cy = config.cy;
    intrinsics_.k1 = config.k1;
    intrinsics_.k2 = config.k2;
    intrinsics_.p1 = config.p1;
    intrinsics_.p2 = config.p2;

    cam_offset_ = cv::Point3f(
        config.cam_offset_x,
        config.cam_offset_y,
        config.cam_offset_z
    );
}

void ArmorSolver::setIntrinsics(const CameraIntrinsics& intrinsics) {
    intrinsics_ = intrinsics;
}

void ArmorSolver::setExtrinsics(float x, float y, float z) {
    cam_offset_ = cv::Point3f(x, y, z);
}

Point3D ArmorSolver::solvePnP(const std::vector<cv::Point2d>& corners, bool is_large) {
    const auto& model_points = is_large ? large_armor_points_ : small_armor_points_;

    cv::Mat rvec, tvec;
    bool success = cv::solvePnP(
        model_points,
        corners,
        intrinsics_.toMat(),
        intrinsics_.toDistCoeffs(),
        rvec, tvec,
        false,
        cv::SOLVEPNP_ITERATIVE
    );

    if (!success) {
        LOG(WARNING) << "PnP solve failed, returning (0,0,0)";
        return Point3D(0, 0, 0);
    }

    // Store rotation vector for armor yaw extraction
    last_rvec_ = rvec;

    // Transform from OpenCV camera frame to RM standard frame
    float x = tvec.at<double>(0) - cam_offset_.x;
    float y = tvec.at<double>(1) - cam_offset_.y;
    float z = tvec.at<double>(2) - cam_offset_.z;

    Point3D result(x, z, -y);  // RM convention: X=right, Y=forward, Z=up

    last_position_ = result;
    last_distance_ = std::sqrt(x*x + y*y + z*z);

    return result;
}

Point3D ArmorSolver::solvePnP(const ArmorObject& armor) {
    std::vector<cv::Point2d> corners = {
        armor.corners.top_left,
        armor.corners.top_right,
        armor.corners.bottom_right,
        armor.corners.bottom_left
    };

    bool is_large = (armor.type == ArmorType::LARGE);
    return solvePnP(corners, is_large);
}

std::pair<float, float> ArmorSolver::calculateAngles(const Point3D& target_3d) {
    // Calculate gimbal angles to aim at target
    // Pitch: rotation around X axis (up/down)
    // Yaw: rotation around Y axis (left/right)

    float x = target_3d.x;
    float y = target_3d.y;
    float z = target_3d.z;

    // Distance in XY plane (horizontal distance)
    float horizontal_dist = std::sqrt(x * x + y * y);

    // Yaw angle: rotation around vertical axis
    float yaw = std::atan2(x, y);

    // Pitch angle: rotation around horizontal axis
    // Positive pitch = aiming up
    float pitch = std::atan2(-z, horizontal_dist);

    return {pitch, yaw};
}

std::pair<float, float> ArmorSolver::applyBallisticCompensation(
    float pitch, float yaw, float distance) {

    if (!config_.use_ballistic_compensation) {
        return {pitch, yaw};
    }

    float v0 = config_.init_velocity;  // m/s
    float g = config_.gravity;         // m/s^2

    // Simplified ballistic model
    // dy/dt = v_y, dv_y/dt = -g
    // We want to find the pitch angle that hits target at (distance, height_diff)

    // Vertical distance (height difference)
    // For now, simple gravity compensation
    float gravity_compensation = 0.5f * g * distance / (v0 * v0);

    // Adjust pitch upward to compensate for gravity
    pitch += gravity_compensation;

    return {pitch, yaw};
}

std::pair<float, float> ArmorSolver::solve(const ArmorObject& armor) {
    // Step 1: PnP to get 3D position
    Point3D pos_3d = solvePnP(armor);

    if (pos_3d.z < 0.1f) {  // Too close or behind
        return {0.0f, 0.0f};
    }

    // Step 2: Calculate gimbal angles
    auto [pitch, yaw] = calculateAngles(pos_3d);

    // Step 3: Apply ballistic compensation
    auto [comp_pitch, comp_yaw] = applyBallisticCompensation(
        pitch, yaw, last_distance_);

    return {comp_pitch, comp_yaw};
}

std::pair<float, float> ArmorSolver::solve(const TrackedTarget& target,
                                            float prediction_dt) {
    // Use armor corners for PnP if available (preferred)
    // This is the correct path: corners -> PnP -> 3D -> angles
    if (target.corners_valid) {
        std::vector<cv::Point2d> corners_vec = {
            target.corners.top_left,
            target.corners.top_right,
            target.corners.bottom_right,
            target.corners.bottom_left
        };

        bool is_large = (target.type == ArmorType::LARGE ||
                         target.type == ArmorType::HERO ||
                         target.type == ArmorType::OUTPOST);
        Point3D pos_3d = solvePnP(corners_vec, is_large);

        if (pos_3d.z < 0.05f) {
            // PnP failed (too close or behind camera)
            return {target.pitch_angle, target.yaw_angle};
        }

        auto [pitch, yaw] = calculateAngles(pos_3d);
        return applyBallisticCompensation(pitch, yaw, last_distance_);
    }

    // Fallback: If corners not available, use stored 3D position
    // (This path is for when tracker maintains its own 3D filter)
    // For now, return last known angles to maintain tracking
    return {target.pitch_angle, target.yaw_angle};
}

std::array<float, 3> ArmorSolver::solve3D(const std::vector<cv::Point2d>& corners, bool is_large) {
    // Solve PnP to get 3D position
    Point3D pos_3d = solvePnP(corners, is_large);
    last_position_ = pos_3d;

    // Calculate gimbal angles and distance
    auto [pitch, yaw] = calculateAngles(pos_3d);

    float distance = std::sqrt(pos_3d.x * pos_3d.x +
                                pos_3d.y * pos_3d.y +
                                pos_3d.z * pos_3d.z);
    last_distance_ = distance;

    return {yaw, pitch, distance};
}

std::array<float, 3> ArmorSolver::solve3D(const ArmorObject& armor) {
    bool is_large = (armor.type == ArmorType::LARGE || armor.type == ArmorType::HERO ||
                     armor.type == ArmorType::OUTPOST);
    std::vector<cv::Point2d> corners_vec = armor.corners.toVector();
    return solve3D(corners_vec, is_large);
}

float ArmorSolver::getArmorYaw() const {
    if (last_rvec_.empty()) return 0.0f;
    
    // Convert Rodrigues rotation vector to rotation matrix
    cv::Mat R;
    cv::Rodrigues(last_rvec_, R);
    
    // Extract yaw from rotation matrix
    // For armor plate facing camera: yaw = atan2(R(1,0), R(0,0))
    // This gives the rotation around camera Z axis (plate orientation)
    float yaw = std::atan2(R.at<double>(1,0), R.at<double>(0,0));
    
    // Convert from camera frame to RM frame
    // Camera Z rotation → RM frame: yaw is the same (both use right-hand rule)
    return yaw;
}

}  // namespace rm_aiming
