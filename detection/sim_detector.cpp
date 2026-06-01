/**
 * @file sim_detector.cpp
 * @brief Simulated detector for Gazebo simulation testing
 */
#include "detection/sim_detector.h"
#include "utils/Logger.h"
#include <chrono>

namespace rm_aiming {

SimDetector::SimDetector() : is_loaded_(false), inference_time_ms_(0.0f) {
    std::random_device rd;
    rng_ = std::mt19937(rd());
}

SimDetector::~SimDetector() = default;

bool SimDetector::loadModel(const std::string& model_path) {
    LOG(INFO) << "[SimDetector] Loading simulated model: " << model_path;
    LOG(INFO) << "[SimDetector] Running in simulation mode (no real inference)";
    is_loaded_ = true;
    return true;
}

std::vector<ArmorObject> SimDetector::detect(const cv::Mat& image) {
    auto start = std::chrono::high_resolution_clock::now();

    std::vector<ArmorObject> objects;

    if (!is_loaded_) {
        LOG(WARNING) << "SimDetector not loaded";
        return objects;
    }

    // If injected detections exist, return those (ground truth mode)
    if (!injected_detections_.empty()) {
        objects = injected_detections_;
        auto end = std::chrono::high_resolution_clock::now();
        inference_time_ms_ = std::chrono::duration<float, std::milli>(end - start).count();
        return objects;
    }

    // Simulate detection with some randomness
    int num_detections = 0;

    // Simulate 0-2 detections per frame
    std::uniform_int_distribution<int> num_dist(0, 2);
    num_detections = num_dist(rng_);

    // Higher detection probability when targets are active
    if (target_active_) {
        std::uniform_int_distribution<int> num_dist_active(1, 3);
        num_detections = num_dist_active(rng_);
    }

    std::uniform_real_distribution<float> x_dist(100.0f, 540.0f);
    std::uniform_real_distribution<float> y_dist(80.0f, 400.0f);
    std::uniform_real_distribution<float> w_dist(30.0f, 60.0f);
    std::uniform_real_distribution<float> h_dist(20.0f, 40.0f);
    std::uniform_real_distribution<float> conf_dist(0.6f, 0.95f);

    for (int i = 0; i < num_detections; i++) {
        ArmorObject obj;

        // Generate random bbox
        float x = x_dist(rng_);
        float y = y_dist(rng_);
        float w = w_dist(rng_);
        float h = h_dist(rng_);

        obj.bbox = cv::Rect2d(x, y, w, h);
        obj.center = cv::Point2d(x + w * 0.5, y + h * 0.5);
        obj.confidence = conf_dist(rng_);
        obj.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();

        // Random armor properties
        std::uniform_int_distribution<int> armor_dist(0, 4);
        std::uniform_int_distribution<int> color_dist(0, 1);

        int armor_num = armor_dist(rng_);
        int color = color_dist(rng_);

        obj.armor_id = armor_num + 1;
        obj.team_color = color;
        obj.class_id = color == 0 ? armor_num : (armor_num + 5);
        obj.type = (armor_num == 0) ? ArmorType::LARGE : ArmorType::SMALL;

        // Set corners
        obj.corners.top_left = cv::Point2d(x, y);
        obj.corners.top_right = cv::Point2d(x + w, y);
        obj.corners.bottom_left = cv::Point2d(x, y + h);
        obj.corners.bottom_right = cv::Point2d(x + w, y + h);

        objects.push_back(obj);
    }

    auto end = std::chrono::high_resolution_clock::now();
    inference_time_ms_ = std::chrono::duration<float, std::milli>(end - start).count();

    return objects;
}

std::vector<ArmorObject> SimDetector::detectWithCorners(
    const cv::Mat& image,
    std::vector<std::vector<cv::Point2d>>& corners) {

    corners.clear();
    auto objects = detect(image);

    for (const auto& obj : objects) {
        std::vector<cv::Point2d> corner(4);
        corner[0] = obj.corners.top_left;
        corner[1] = obj.corners.top_right;
        corner[2] = obj.corners.bottom_right;
        corner[3] = obj.corners.bottom_left;
        corners.push_back(corner);
    }

    return objects;
}

bool SimDetector::isLoaded() const { return is_loaded_; }
float SimDetector::getLastInferenceTime() const { return inference_time_ms_; }
std::string SimDetector::getName() const { return "SimDetector"; }

void SimDetector::configure(const DetectorConfig& config) {
    // No specific configuration needed for simulator
}

void SimDetector::setTargetActive(bool active) { target_active_ = active; }

void SimDetector::injectDetections(const std::vector<ArmorObject>& detections) {
    injected_detections_ = detections;
}

}  // namespace rm_aiming
