/**
 * @file gimbal_controller.cpp
 * @brief Gimbal controller implementation
 */
#include "control/gimbal_controller.h"
#include "utils/Logger.h"
#include <cmath>

namespace rm_aiming {

// ============================================================
// PIDController Implementation
// ============================================================

PIDController::PIDController(float P, float I, float D, float max_out, float max_iout) {
    configure(P, I, D, max_out, max_iout);
}

void PIDController::configure(float P, float I, float D, float max_out, float max_iout) {
    P_ = P;
    I_ = I;
    D_ = D;
    max_out_ = max_out;
    max_iout_ = max_iout;
}

float PIDController::compute(float target, float current, float dt) {
    float error = target - current;

    // Proportional term
    float p_term = P_ * error;

    // Integral term (with anti-windup)
    integral_ += error * dt;
    // Clamp integral
    integral_ = std::clamp(integral_, -max_iout_ / (I_ + 1e-6f), max_iout_ / (I_ + 1e-6f));
    float i_term = I_ * integral_;

    // Derivative term (with low-pass filter to reduce noise)
    float derivative = (error - last_error_) / (dt + 1e-6f);
    derivative = derivative_filter_ * derivative + (1 - derivative_filter_) * last_derivative_;
    last_derivative_ = derivative;
    float d_term = D_ * derivative;

    // Total output
    float output = p_term + i_term + d_term;

    // Clamp output
    output = std::clamp(output, -max_out_, max_out_);

    last_error_ = error;
    last_output_ = output;

    return output;
}

void PIDController::reset() {
    integral_ = 0;
    last_error_ = 0;
    last_derivative_ = 0;
    last_output_ = 0;
    first_run_ = true;
}

// ============================================================
// GimbalController Implementation
// ============================================================

GimbalController::GimbalController() {
    // Default parameters
}

void GimbalController::configure(const ControlConfig& config) {
    pitch_controller_.configure(
        config.pitch_P, config.pitch_I, config.pitch_D,
        config.max_pitch_out, config.pitch_P * 0.1f
    );
    yaw_controller_.configure(
        config.yaw_P, config.yaw_I, config.yaw_D,
        config.max_yaw_out, config.yaw_P * 0.1f
    );
}

void GimbalController::setTarget(float pitch_target, float yaw_target) {
    target_pitch_ = pitch_target;
    target_yaw_ = yaw_target;
}

GimbalCommand GimbalController::update(float current_pitch, float current_yaw, float dt) {
    GimbalState state;
    state.pitch_angle = current_pitch;
    state.yaw_angle = current_yaw;
    state.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return update(state, dt);
}

GimbalCommand GimbalController::update(const GimbalState& state, float dt) {
    GimbalCommand cmd;

    if (!auto_aim_enabled_) {
        // Return zero velocity when disabled
        cmd.pitch_velocity = 0;
        cmd.yaw_velocity = 0;
        cmd.auto_aim_mode = false;
        cmd.timestamp = state.timestamp;
        last_command_ = cmd;
        return cmd;
    }

    // Calculate error for deadband
    float pitch_error = target_pitch_ - state.pitch_angle;
    float yaw_error = target_yaw_ - state.yaw_angle;

    // Apply deadband
    if (std::abs(pitch_error) < pitch_deadband_) pitch_error = 0;
    if (std::abs(yaw_error) < yaw_deadband_) yaw_error = 0;

    // Outer loop: Position -> Velocity
    float target_pitch_vel = pitch_controller_.compute(target_pitch_, state.pitch_angle, dt);
    float target_yaw_vel = yaw_controller_.compute(target_yaw_, state.yaw_angle, dt);

    // Feed-forward: add velocity based on error rate
    if (use_feedforward_) {
        target_pitch_vel += feedforward_gain_ * pitch_error * 5.0f;
        target_yaw_vel += feedforward_gain_ * yaw_error * 5.0f;
    }

    // Build command
    cmd.pitch_target = target_pitch_;
    cmd.yaw_target = target_yaw_;
    cmd.pitch_velocity = target_pitch_vel;
    cmd.yaw_velocity = target_yaw_vel;
    cmd.auto_aim_mode = true;
    cmd.shoot_request = false;
    cmd.timestamp = state.timestamp;

    last_command_ = cmd;
    return cmd;
}

void GimbalController::reset() {
    pitch_controller_.reset();
    yaw_controller_.reset();
    target_pitch_ = 0;
    target_yaw_ = 0;
}

bool GimbalController::isAiming() const {
    float pitch_err = std::abs(target_pitch_ - last_command_.pitch_target);
    float yaw_err = std::abs(target_yaw_ - last_command_.yaw_target);
    return (pitch_err < pitch_deadband_ * 2) && (yaw_err < yaw_deadband_ * 2);
}

float GimbalController::getTrackingError() const {
    float pitch_err = std::abs(target_pitch_ - last_command_.pitch_target);
    float yaw_err = std::abs(target_yaw_ - last_command_.yaw_target);
    return std::sqrt(pitch_err * pitch_err + yaw_err * yaw_err);
}

}  // namespace rm_aiming
