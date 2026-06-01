/**
 * @file gimbal_controller.h
 * @brief Dual-loop PID gimbal controller
 */
#pragma once

#include "utils/types.h"
#include <vector>

namespace rm_aiming {

/**
 * @brief Single-axis PID controller
 */
class PIDController {
public:
    PIDController() {}
    PIDController(float P, float I, float D, float max_out, float max_iout);

    void configure(float P, float I, float D, float max_out, float max_iout);

    /**
     * @brief Compute PID output
     * @param target Target value
     * @param current Current measurement
     * @param dt Time step (seconds)
     */
    float compute(float target, float current, float dt);

    /**
     * @brief Reset controller state
     */
    void reset();

    /**
     * @brief Set derivative filter coefficient
     */
    void setDerivativeFilter(float alpha) { derivative_filter_ = alpha; }

    float getLastOutput() const { return last_output_; }
    float getIntegral() const { return integral_; }

private:
    float P_ = 0, I_ = 0, D_ = 0;
    float max_out_ = 3.14f;
    float max_iout_ = 0.5f;

    float last_error_ = 0;
    float last_derivative_ = 0;
    float integral_ = 0;
    float last_output_ = 0;
    float derivative_filter_ = 0.9f;  // Low-pass filter for derivative

    bool first_run_ = true;
};

/**
 * @brief Dual-loop gimbal controller (pitch + yaw)
 */
class GimbalController {
public:
    GimbalController();

    /**
     * @brief Configure with parameters
     */
    void configure(const ControlConfig& config);

    /**
     * @brief Set target angles
     * @param pitch_target Target pitch angle (rad)
     * @param yaw_target Target yaw angle (rad)
     */
    void setTarget(float pitch_target, float yaw_target);

    /**
     * @brief Update controller with current state
     * @param current_pitch Current pitch angle (rad)
     * @param current_yaw Current yaw angle (rad)
     * @param dt Time step (seconds)
     * @return Gimbal command (angular velocities)
     */
    GimbalCommand update(float current_pitch, float current_yaw, float dt);

    /**
     * @brief Update with full state feedback
     */
    GimbalCommand update(const GimbalState& state, float dt);

    /**
     * @brief Reset controller
     */
    void reset();

    /**
     * @brief Enable/disable auto aim
     */
    void setAutoAim(bool enabled) { auto_aim_enabled_ = enabled; }

    /**
     * @brief Check if aiming at target
     */
    bool isAiming() const;
    float getTrackingError() const;

private:
    PIDController pitch_controller_;
    PIDController yaw_controller_;

    float target_pitch_ = 0;
    float target_yaw_ = 0;

    bool auto_aim_enabled_ = true;

    // Anti-windup
    float pitch_deadband_ = 0.005f;  // rad
    float yaw_deadband_ = 0.005f;     // rad

    // Feed-forward
    bool use_feedforward_ = true;
    float feedforward_gain_ = 1.0f;

    GimbalCommand last_command_;
};

}  // namespace rm_aiming
