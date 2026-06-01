/**
 * @file sensor_source.cpp
 * @brief Sensor source implementations
 */
#include "simulation/sensor_source.h"
#include "utils/Logger.h"
#include <cstdlib>
#include <ctime>

namespace rm_aiming {

VideoSource::VideoSource(const std::string& path) : path_(path) {}

bool VideoSource::open() {
    cap_.open(path_);
    if (!cap_.isOpened()) {
        LOG(ERROR) << "Failed to open video: " << path_;
        return false;
    }
    LOG(INFO) << "Video opened: " << path_;
    return true;
}

void VideoSource::close() {
    cap_.release();
}

bool VideoSource::isOpened() const {
    return cap_.isOpened();
}

cv::Mat VideoSource::getFrame() {
    cv::Mat frame;
    cap_ >> frame;
    if (!frame.empty()) frame_count_++;
    return frame;
}

bool VideoSource::grab(cv::Mat& frame) {
    if (!cap_.read(frame)) return false;
    if (!frame.empty()) frame_count_++;
    return true;
}

// ============================================================
// SimulatedCameraSource Implementation
// ============================================================

SimulatedCameraSource::SimulatedCameraSource(int width, int height, int fps)
    : width_(width), height_(height), fps_(fps) {

    // Default intrinsics
    intrinsics_ = CameraIntrinsics();
    intrinsics_.fx = 886.5f;
    intrinsics_.fy = 886.5f;
    intrinsics_.cx = width / 2.0f;
    intrinsics_.cy = height / 2.0f;
}

bool SimulatedCameraSource::open() {
    frame_ = cv::Mat(height_, width_, CV_8UC3, cv::Scalar(20, 20, 20));
    opened_ = true;
    LOG(INFO) << "Simulated camera opened: " << width_ << "x" << height_ << "@" << fps_ << "fps";
    return true;
}

void SimulatedCameraSource::close() {
    opened_ = false;
}

bool SimulatedCameraSource::isOpened() const {
    return opened_;
}

cv::Mat SimulatedCameraSource::getFrame() {
    if (!opened_) return {};

    // Generate synthetic scene
    frame_.setTo(cv::Scalar(20, 20, 20));

    // Draw grid pattern
    cv::Scalar grid_color(60, 60, 60);
    for (int y = 0; y < height_; y += 40) {
        cv::line(frame_, cv::Point(0, y), cv::Point(width_, y), grid_color, 1);
    }
    for (int x = 0; x < width_; x += 40) {
        cv::line(frame_, cv::Point(x, 0), cv::Point(x, height_), grid_color, 1);
    }

    // Draw injected detections (simulated armor plates)
    for (const auto& det : injected_detections_) {
        const auto& bbox = det.first;
        int class_id = det.second;

        // Color based on class (red=0-4, blue=5-9)
        cv::Scalar color = (class_id < 5) ?
            cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);

        // Draw bounding box
        cv::rectangle(frame_, bbox, color, 2);

        // Draw label
        std::string label = (class_id < 5) ?
            "RED_" + std::to_string(class_id + 1) :
            "BLUE_" + std::to_string(class_id - 4);
        cv::putText(frame_, label, cv::Point(bbox.x, bbox.y - 5),
            cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);

        // Draw armor plate corners (simulate detected corners)
        cv::circle(frame_, cv::Point(bbox.x, bbox.y), 4, color, -1);
        cv::circle(frame_, cv::Point(bbox.x + bbox.width, bbox.y), 4, color, -1);
        cv::circle(frame_, cv::Point(bbox.x + bbox.width, bbox.y + bbox.height), 4, color, -1);
        cv::circle(frame_, cv::Point(bbox.x, bbox.y + bbox.height), 4, color, -1);
    }

    // Add noise
    cv::Mat noise(frame_.size(), frame_.type());
    cv::randn(noise, cv::Scalar(0), cv::Scalar(5));
    frame_ = frame_ + noise;

    // Simulate FPS
    static auto last_time = std::chrono::steady_clock::now();
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<float>(now - last_time).count();
    float target_dt = 1.0f / fps_;
    if (elapsed < target_dt) {
        // Sleep for remaining time (in production, this would be done properly)
    }
    last_time = now;

    return frame_.clone();
}

// ============================================================
// CameraSource Implementation
// ============================================================

CameraSource::CameraSource(int camera_id, int width, int height, int fps)
    : camera_id_(camera_id), width_(width), height_(height), fps_(fps) {
    intrinsics_.fx = 886.5331f;
    intrinsics_.fy = 886.5331f;
    intrinsics_.cx = static_cast<float>(width) / 2.0f;
    intrinsics_.cy = static_cast<float>(height) / 2.0f;
}

bool CameraSource::open() {
    cap_.open(camera_id_);
    if (!cap_.isOpened()) {
        LOG(ERROR) << "Failed to open camera " << camera_id_;
        return false;
    }
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, width_);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height_);
    cap_.set(cv::CAP_PROP_FPS, fps_);
    LOG(INFO) << "Camera opened: " << width_ << "x" << height_ << "@" << fps_ << "fps";
    return true;
}

void CameraSource::close() {
    if (cap_.isOpened()) cap_.release();
}

bool CameraSource::isOpened() const {
    return cap_.isOpened();
}

cv::Mat CameraSource::getFrame() {
    cv::Mat frame;
    if (!cap_.isOpened()) return frame;
    cap_ >> frame;
    return frame;
}

bool CameraSource::grab(cv::Mat& frame) {
    if (!cap_.isOpened()) return false;
    return cap_.read(frame);
}

void CameraSource::setExposure(float exposure_ms) {
    if (cap_.isOpened()) cap_.set(cv::CAP_PROP_EXPOSURE, exposure_ms);
}

void CameraSource::setGain(float gain_db) {
    if (cap_.isOpened()) cap_.set(cv::CAP_PROP_GAIN, gain_db);
}

bool SimulatedCameraSource::grab(cv::Mat& frame) {
    frame = getFrame();
    return !frame.empty();
}

void SimulatedCameraSource::injectDetection(const cv::Rect2d& bbox, int class_id) {
    // Check if we already have this detection
    for (auto& det : injected_detections_) {
        if (det.second == class_id) {
            det.first = bbox;
            return;
        }
    }
    injected_detections_.push_back({bbox, class_id});
}

}  // namespace rm_aiming
