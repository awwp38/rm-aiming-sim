/**
 * @file sensor_source.h
 * @brief Abstract sensor source interface for simulation/real camera
 *
 * This interface is the key abstraction point for switching between
 * simulation and real-world deployment.
 *
 * SIMULATION mode:
 *   - GazeboImageSource: Subscribe to ROS2/Gazebo image topic
 *   - VideoSource: Read from video file for testing
 *
 * REAL mode:
 *   - CameraSource: Industrial camera (MV camera, USB camera, etc.)
 *   - ROS2ImageSource: Subscribe to ROS2 image topic from real camera
 */
#pragma once

#include "utils/types.h"
#include "control/armor_solver.h"
#include <opencv2/opencv.hpp>
#include <memory>

namespace rm_aiming {

/**
 * @brief Base class for all sensor sources
 */
class ISensorSource {
public:
    virtual ~ISensorSource() = default;

    /**
     * @brief Open sensor connection
     * @return true if opened successfully
     */
    virtual bool open() = 0;

    /**
     * @brief Close sensor connection
     */
    virtual void close() = 0;

    /**
     * @brief Check if sensor is open
     */
    virtual bool isOpened() const = 0;

    /**
     * @brief Get single frame (blocking)
     */
    virtual cv::Mat getFrame() = 0;

    /**
     * @brief Try to get frame (non-blocking)
     * @return true if frame was retrieved
     */
    virtual bool grab(cv::Mat& frame) = 0;

    /**
     * @brief Get sensor type name
     */
    virtual std::string getType() const = 0;

    /**
     * @brief Get camera intrinsics if available
     */
    virtual CameraIntrinsics getIntrinsics() const {
        return CameraIntrinsics();  // Default
    }

    /**
     * @brief Set exposure/gain (for camera sources)
     */
    virtual void setExposure(float exposure_ms) {}
    virtual void setGain(float gain_db) {}
};

/**
 * @brief Video file source for testing
 */
class VideoSource : public ISensorSource {
public:
    explicit VideoSource(const std::string& path);

    bool open() override;
    void close() override;
    bool isOpened() const override;
    cv::Mat getFrame() override;
    bool grab(cv::Mat& frame) override;
    std::string getType() const override { return "Video"; }

private:
    cv::VideoCapture cap_;
    std::string path_;
    int frame_count_ = 0;
};

/**
 * @brief Simulated camera source (placeholder for Gazebo integration)
 *
 * In production, this would subscribe to Gazebo/ROS2 image topic.
 * For now, it can generate synthetic test patterns.
 */
class SimulatedCameraSource : public ISensorSource {
public:
    SimulatedCameraSource(int width = 640, int height = 480, int fps = 60);

    bool open() override;
    void close() override;
    bool isOpened() const override;
    cv::Mat getFrame() override;
    bool grab(cv::Mat& frame) override;
    std::string getType() const override { return "Simulated"; }
    CameraIntrinsics getIntrinsics() const override { return intrinsics_; }

    /**
     * @brief Inject simulated detection into camera feed
     */
    void injectDetection(const cv::Rect2d& bbox, int class_id);

    /**
     * @brief Set intrinsics
     */
    void setIntrinsics(const CameraIntrinsics& intrinsics) {
        intrinsics_ = intrinsics;
    }

private:
    int width_, height_, fps_;
    bool opened_ = false;
    cv::Mat frame_;
    std::vector<std::pair<cv::Rect2d, int>> injected_detections_;
    CameraIntrinsics intrinsics_;
};

/**
 * @brief Real camera source using OpenCV VideoCapture
 */
class CameraSource : public ISensorSource {
public:
    CameraSource(int camera_id = 0, int width = 640, int height = 480, int fps = 120);

    bool open() override;
    void close() override;
    bool isOpened() const override;
    cv::Mat getFrame() override;
    bool grab(cv::Mat& frame) override;
    std::string getType() const override { return "Camera"; }
    CameraIntrinsics getIntrinsics() const override { return intrinsics_; }

    void setExposure(float exposure_ms) override;
    void setGain(float gain_db) override;

private:
    cv::VideoCapture cap_;
    int camera_id_, width_, height_, fps_;
    CameraIntrinsics intrinsics_;
};

}  // namespace rm_aiming
