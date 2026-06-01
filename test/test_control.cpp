/**
 * @file test_control.cpp
 * @brief Unit tests for control module
 */
#include "control/armor_solver.h"
#include "control/gimbal_controller.h"
#include "utils/Logger.h"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace rm_aiming;

void test_pnp_solver() {
    LOG(INFO) << "Testing PnP solver...";
    
    ArmorSolver solver;
    
    // Configure with camera intrinsics
    ControlConfig config;
    config.fx = 886.5f;
    config.fy = 886.5f;
    config.cx = 320.0f;
    config.cy = 240.0f;
    solver.configure(config);
    
    // Create synthetic corner detections (square at 2m distance)
    // Front face of armor plate
    std::vector<cv::Point2d> corners = {
        cv::Point2d(280, 200),  // TL
        cv::Point2d(360, 200),  // TR
        cv::Point2d(360, 280),  // BR
        cv::Point2d(280, 280)   // BL
    };
    
    Point3D pos_3d = solver.solvePnP(corners, false);
    
    // Should be at reasonable distance
    float dist = std::sqrt(pos_3d.x*pos_3d.x + pos_3d.y*pos_3d.y + pos_3d.z*pos_3d.z);
    assert(dist > 0.1f && dist < 10.0f);
    
    LOG(INFO) << "PnP solver tests passed";
}

void test_angle_calculation() {
    LOG(INFO) << "Testing angle calculation...";
    
    ArmorSolver solver;
    
    // Test case: target directly ahead
    Point3D ahead(0, 2, 0);
    auto [pitch, yaw] = solver.calculateAngles(ahead);
    assert(std::abs(yaw) < 0.01f);  // Should be centered
    assert(std::abs(pitch) < 0.01f);  // Should be level
    
    // Test case: target to the right
    Point3D right(1, 2, 0);
    auto [pitch_r, yaw_r] = solver.calculateAngles(right);
    assert(yaw_r > 0);  // Positive yaw = right
    
    // Test case: target above
    Point3D above(0, 2, 1);
    auto [pitch_u, yaw_u] = solver.calculateAngles(above);
    assert(pitch_u < 0);  // Negative pitch = up (screen coordinates)
    
    LOG(INFO) << "Angle calculation tests passed";
}

void test_pid_controller() {
    LOG(INFO) << "Testing PID controller...";
    
    PIDController pid;
    pid.configure(1.0f, 0.0f, 0.1f, 10.0f, 5.0f);
    
    // Test step response
    float target = 1.0f;
    float current = 0.0f;
    float dt = 0.01f;
    
    float output = pid.compute(target, current, dt);
    assert(output > 0);  // Should output positive to increase
    
    // Continue until close to target
    for (int i = 0; i < 100; i++) {
        current += output * dt * 0.1f;  // Simplified plant model
        output = pid.compute(target, current, dt);
    }
    
    assert(std::abs(current - target) < 0.5f);
    
    LOG(INFO) << "PID controller tests passed";
}

void test_pid_tuning() {
    LOG(INFO) << "Testing PID anti-windup...";
    
    PIDController pid;
    pid.configure(1.0f, 0.5f, 0.1f, 10.0f, 2.0f);  // High I for testing
    
    // Large error - integral should build up but saturate
    float integral_before = pid.getIntegral();
    
    for (int i = 0; i < 100; i++) {
        pid.compute(100.0f, 0.0f, 0.01f);  // Large step
    }
    
    float integral_after = pid.getIntegral();
    // Integral should be bounded by max_iout
    assert(std::abs(integral_after) <= 2.5f);  // Some tolerance
    
    LOG(INFO) << "PID anti-windup tests passed";
}

void test_gimbal_controller() {
    LOG(INFO) << "Testing gimbal controller...";
    
    GimbalController gimbal;
    
    ControlConfig config;
    config.pitch_P = 8.0f;
    config.pitch_I = 0.0f;
    config.pitch_D = 0.5f;
    config.yaw_P = 8.0f;
    config.yaw_I = 0.0f;
    config.yaw_D = 0.5f;
    gimbal.configure(config);
    
    // Set target
    gimbal.setTarget(0.1f, -0.1f);
    
    // Update with current state
    GimbalState state;
    state.pitch_angle = 0.0f;
    state.yaw_angle = 0.0f;
    
    GimbalCommand cmd = gimbal.update(state, 0.01f);
    
    // Should command positive pitch (down) and positive yaw (left)
    assert(cmd.pitch_target > 0);
    assert(cmd.yaw_target < 0);
    
    LOG(INFO) << "Gimbal controller tests passed";
}

void test_ballistic_compensation() {
    LOG(INFO) << "Testing ballistic compensation...";
    
    ArmorSolver solver;
    
    ControlConfig config;
    config.init_velocity = 28.0f;
    config.gravity = 9.81f;
    config.use_ballistic_compensation = true;
    solver.configure(config);
    
    // No compensation case
    config.use_ballistic_compensation = false;
    solver.configure(config);
    
    auto [pitch1, yaw1] = solver.applyBallisticCompensation(0.0f, 0.0f, 5.0f);
    assert(std::abs(pitch1) < 0.001f);  // Should be unchanged
    
    // With compensation case
    config.use_ballistic_compensation = true;
    solver.configure(config);
    
    auto [pitch2, yaw2] = solver.applyBallisticCompensation(0.0f, 0.0f, 5.0f);
    assert(pitch2 > pitch1);  // Should compensate upward
    
    LOG(INFO) << "Ballistic compensation tests passed";
}

int main(int argc, char** argv) {
    LOG(INFO) << "========================================";
    LOG(INFO) << "Running Control Unit Tests";
    LOG(INFO) << "========================================";
    
    try {
        test_pnp_solver();
        test_angle_calculation();
        test_pid_controller();
        test_pid_tuning();
        test_gimbal_controller();
        test_ballistic_compensation();
        
        LOG(INFO) << "========================================";
        LOG(INFO) << "All control tests PASSED!";
        LOG(INFO) << "========================================";
        return 0;
    } catch (const std::exception& e) {
        LOG(ERROR) << "Test failed: " << e.what();
        return 1;
    }
}
