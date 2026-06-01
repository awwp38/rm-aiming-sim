/**
 * @file sim_detector.h
 * @brief Simulated detector for Gazebo simulation testing
 */
#pragma once

#include "detector.h"
#include <random>

namespace rm_aiming {

/**
 * @brief Simulated detector for testing
 *
 * Generates fake armor detections based on predefined target positions.
 * This simulates what the real YOLOv8 detector would output.
 */
class SimDetector : public IDetector {
public:
    SimDetector();
    ~SimDetector() override;

    bool loadModel(const std::string& model_path) override;
    std::vector<ArmorObject> detect(const cv::Mat& image) override;
    std::vector<ArmorObject> detectWithCorners(
        const cv::Mat& image,
        std::vector<std::vector<cv::Point2d>>& corners) override;
    bool isLoaded() const override;
    float getLastInferenceTime() const override;
    std::string getName() const override;
    void configure(const DetectorConfig& config) override;
    DetectionModelType getDetectionMode() const override { return DetectionModelType::BBOX; }

    /**
     * @brief Set whether target is active (affects detection probability)
     */
    void setTargetActive(bool active);

    /**
     * @brief Inject ground truth detections (for simulation with known targets)
     */
    void injectDetections(const std::vector<ArmorObject>& detections);

private:
    bool is_loaded_;
    float inference_time_ms_;
    bool target_active_ = false;
    std::vector<ArmorObject> injected_detections_;
    std::mt19937 rng_;
};

}  // namespace rm_aiming
