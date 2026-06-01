/**
 * @file armor_aiming_pipeline.h
 * @brief Complete armor aiming pipeline integrating all modules
 */
#pragma once

#include "detection/detector.h"
#include "detection/yolo_detector.h"
#include "tracking/ekf_tracker.h"
#include "control/armor_solver.h"
#include "control/gimbal_controller.h"
#include "simulation/sensor_source.h"
#include "utils/types.h"
#include "utils/Logger.h"
#include <memory>
#include <chrono>
#include <filesystem>
#include <map>

namespace rm_aiming {

/**
 * @brief Complete armor aiming pipeline
 *
 * This is the main integration class that connects:
 *   Sensor Input → Detection → Tracking → PnP/Ballistic → PID Control → Output
 *
 * Deployment modes:
 *   SIMULATION: Use SimulatedCameraSource + simulated detector
 *   REAL: Use CameraSource + YOLOv8 TensorRT detector
 */
class ArmorAimingPipeline {
public:
    enum class Mode {
        SIMULATION,  // Simulation mode (Gazebo)
        REAL          // Real machine mode
    };

    ArmorAimingPipeline();
    ~ArmorAimingPipeline();

    /**
     * @brief Initialize pipeline with configuration files
     */
    bool init(const std::string& config_dir, Mode mode);

    /**
     * @brief Run single pipeline step
     * @return true if target is being tracked
     */
    bool step();

    /**
     * @brief Get latest gimbal command
     */
    const GimbalCommand& getCommand() const { return last_command_; }

    /**
     * @brief Get all tracked targets
     */
    std::vector<TrackedTarget> getTargets() const;

    /**
     * @brief Get best target (closest, highest priority)
     */
    const TrackedTarget* getBestTarget() const { return best_target_; }

    /**
     * @brief Get last frame with visualization
     */
    const cv::Mat& getVisualization() const { return vis_frame_; }

    /**
     * @brief Get frame rate
     */
    float getFPS() const { return fps_; }

    /**
     * @brief Get total processing time per frame
     */
    float getProcessingTime() const { return total_time_ms_; }

    /**
     * @brief Reset pipeline state
     */
    void reset();

    /**
     * @brief Enable/disable auto aim
     */
    void setAutoAim(bool enabled) {
        gimbal_ctrl_.setAutoAim(enabled);
    }

    /**
     * @brief Get pipeline info
     */
    std::string getInfo() const;

    /**
     * @brief Reload configs at runtime (P0 hot-reload)
     */
    bool reloadConfigs();

    /**
     * @brief Inject ground truth detections for simulation testing
     */
    void injectDetections(const std::vector<ArmorObject>& detections);

private:
    // Sensor source
    std::unique_ptr<ISensorSource> sensor_;

    // Detection
    std::unique_ptr<IDetector> detector_;
    bool detector_loaded_ = false;

    // Tracking
    EKFTracker tracker_;

    // Control
    ArmorSolver armor_solver_;
    GimbalController gimbal_ctrl_;

    // State
    Mode mode_ = Mode::SIMULATION;
    cv::Mat current_frame_;
    cv::Mat vis_frame_;
    GimbalCommand last_command_;
    std::vector<ArmorObject> last_detections_;
    std::vector<TrackedTarget> last_tracks_;
    const TrackedTarget* best_target_ = nullptr;

    // Timing
    float fps_ = 0.0f;
    float total_time_ms_ = 0.0f;
    float detect_time_ms_ = 0.0f;
    float track_time_ms_ = 0.0f;
    float control_time_ms_ = 0.0f;

    int frame_count_ = 0;
    std::chrono::steady_clock::time_point last_frame_time_ = std::chrono::steady_clock::now();


    // Configs
    DetectorConfig detector_config_;
    TrackerConfig tracker_config_;
    ControlConfig control_config_;

    // Hot-reload (P0)
    std::string config_dir_;
    std::map<std::string, std::filesystem::file_time_type> config_mtimes_;
    int reload_counter_ = 0;
    static constexpr int RELOAD_INTERVAL = 30;  // Check every N frames

    // Internal methods
    bool loadConfigs(const std::string& config_dir);
    bool initSensor(Mode mode);
    bool initDetector();
    TrackedTarget* selectBestTarget(const std::vector<TrackedTarget>& targets);
    void visualize(const cv::Mat& frame,
                   const std::vector<ArmorObject>& detections,
                   const std::vector<TrackedTarget>& tracks,
                   const TrackedTarget* best);
    void updateFPS();
};

}  // namespace rm_aiming
