/**
 * @file armor_solver.h
 * @brief PnP solver and ballistic compensation for armor aiming
 */
#pragma once

#include "utils/types.h"
#include <opencv2/opencv.hpp>
#include <array>

namespace rm_aiming {

/**
 * @brief Camera intrinsic parameters
 */
struct CameraIntrinsics {
    float fx, fy, cx, cy;
    float k1, k2, p1, p2;

    CameraIntrinsics() {
        fx = fy = 886.5f;
        cx = cy = 320.0f;
        k1 = k2 = p1 = p2 = 0.0f;
    }

    cv::Mat toMat() const {
        return (cv::Mat_<double>(3, 3) <<
            fx, 0, cx,
            0, fy, cy,
            0, 0, 1
        );
    }

    cv::Mat toDistCoeffs() const {
        return (cv::Mat_<double>(4, 1) << k1, k2, p1, p2);
    }
};

/**
 * @brief PnP Solver with ballistic compensation
 *
 * Responsibilities:
 * 1. Solve PnP to get 3D position from 2D corners
 * 2. Calculate gimbal angles (pitch, yaw)
 * 3. Apply ballistic compensation
 */
class ArmorSolver {
public:
    ArmorSolver();

    /**
     * @brief Configure solver with parameters
     */
    void configure(const ControlConfig& config);

    /**
     * @brief Set camera intrinsic parameters
     */
    void setIntrinsics(const CameraIntrinsics& intrinsics);

    /**
     * @brief Set camera offset from gimbal center
     */
    void setExtrinsics(float x, float y, float z);

    /**
     * @brief Solve PnP for a single armor plate
     * @param corners 4 corner points in image coordinates
     * @param is_large true for large armor plate
     * @return 3D position in gimbal frame (meters)
     */
    Point3D solvePnP(const std::vector<cv::Point2d>& corners, bool is_large);

    /**
     * @brief Solve PnP from ArmorObject
     */
    Point3D solvePnP(const ArmorObject& armor);

    /**
     * @brief Calculate gimbal angles to aim at target
     * @param target_3d Target position in gimbal frame
     * @return (pitch, yaw) angles in radians
     */
    std::pair<float, float> calculateAngles(const Point3D& target_3d);

    /**
     * @brief Apply ballistic compensation
     * @param pitch Initial pitch angle
     * @param yaw Initial yaw angle
     * @param distance Distance to target
     * @return Compensated (pitch, yaw)
     */
    std::pair<float, float> applyBallisticCompensation(
        float pitch, float yaw, float distance);

    /**
     * @brief Solve complete aiming problem
     * @param armor Detected armor object
     * @return (pitch, yaw) compensated angles
     */
    std::pair<float, float> solve(const ArmorObject& armor);

    /**
     * @brief Solve with tracked target and prediction
     * @param target Tracked target with predicted state
     * @param prediction_dt Prediction time horizon in seconds (default 0)
     * @return (pitch, yaw) compensated angles
     */
    std::pair<float, float> solve(const TrackedTarget& target,
                                  float prediction_dt = 0.0f);

    /**
     * @brief P0: Solve PnP and return 3D observation for EKF
     * @return (yaw, pitch, distance) in gimbal coordinates
     */
    std::array<float, 3> solve3D(const std::vector<cv::Point2d>& corners, bool is_large);
    std::array<float, 3> solve3D(const ArmorObject& armor);

    // Getters
    float getLastDistance() const { return last_distance_; }
    const Point3D& getLastPosition() const { return last_position_; }
    float getArmorYaw() const;  // EPNP rotation yaw (rad, RM frame)

private:
    /**
     * @brief Initialize armor 3D models
     */
    void initArmorModels();

    /**
     * @brief Get armor point model based on type
     */
    const std::vector<cv::Point3f>& getArmorPoints(ArmorType type);

    // Configuration
    ControlConfig config_;

    // Camera parameters
    CameraIntrinsics intrinsics_;
    cv::Point3f cam_offset_;  // Camera offset from gimbal center

    // Armor models (3D points)
    std::vector<cv::Point3f> small_armor_points_;
    std::vector<cv::Point3f> large_armor_points_;

    // State
    Point3D last_position_;
    float last_distance_ = 0.0f;
    cv::Mat last_rvec_;      // EPNP rotation vector (Rodrigues)
};

}  // namespace rm_aiming
