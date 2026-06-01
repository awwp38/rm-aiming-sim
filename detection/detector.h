/**
 * @file detector.h
 * @brief Armor plate detector interface
 *
 * This interface abstracts the detection backend, allowing easy switching
 * between simulation (SimDetector) and real-world (YOLOv8 TensorRT) deployments.
 *
 * Supported detection modes:
 *   - BBOX: Standard YOLO bbox detection, corners estimated from bbox center
 *   - KEYPOINT: YOLO-Pose keypoint detection, corners detected directly (SOTA)
 *   - RTDETR: Transformer-based RT-DETR detection (planned)
 */
#pragma once

#include "utils/types.h"
#include <vector>
#include <string>
#include <memory>

namespace rm_aiming {

// Forward declarations
class YOLOv8Detector;
class SimDetector;
class RTDETRDetector;

/**
 * @brief Base class for armor plate detectors
 *
 * Supported modes:
 *   - BBOX: Standard detection, corners estimated from bbox center (fallback)
 *   - KEYPOINT: YOLO-Pose, corners detected directly (SOTA, recommended)
 *   - RTDETR: Transformer-based detection (planned)
 *
 * Usage:
 *   std::unique_ptr<IDetector> detector = DetectorFactory::create(DetectorFactory::Type::YOLOV8);
 *   detector->configure(config);  // Set detection_mode = KEYPOINT for SOTA
 *   detector->loadModel("path/to/model.engine");
 *   auto objects = detector->detect(image);
 *   // In KEYPOINT mode, corners come from model directly (best for PnP)
 *   // In BBOX mode, corners are estimated from bbox
 */
class IDetector {
public:
    virtual ~IDetector() = default;

    /**
     * @brief Load detection model from file
     * @param model_path Path to TensorRT engine or ONNX model
     * @return true if loaded successfully
     */
    virtual bool loadModel(const std::string& model_path) = 0;

    /**
     * @brief Detect armor plates in image
     * @param image Input image (BGR format, any size)
     * @return Vector of detected armor objects
     *         - In KEYPOINT mode: corners are from model (preferred for PnP)
     *         - In BBOX mode: corners are estimated from bbox
     */
    virtual std::vector<ArmorObject> detect(const cv::Mat& image) = 0;

    /**
     * @brief Detect with explicit corner keypoints (for PnP)
     *
     * Preferred method for KEYPOINT mode — explicitly returns corner data.
     * In BBOX mode, corners are estimated from bbox (not recommended).
     *
     * @param image Input image
     * @param corners Output corners for each detection (4 points per armor)
     * @return Vector of detected armor objects
     */
    virtual std::vector<ArmorObject> detectWithCorners(
        const cv::Mat& image,
        std::vector<std::vector<cv::Point2d>>& corners
    ) = 0;

    /**
     * @brief Check if model is loaded
     */
    virtual bool isLoaded() const = 0;

    /**
     * @brief Get last inference time (ms)
     */
    virtual float getLastInferenceTime() const = 0;

    /**
     * @brief Get detector name
     */
    virtual std::string getName() const = 0;

    /**
     * @brief Configure detector parameters
     * @param config Must include detection_mode (KEYPOINT recommended for SOTA)
     */
    virtual void configure(const DetectorConfig& config) = 0;

    /**
     * @brief Get current detection mode
     */
    virtual DetectionModelType getDetectionMode() const = 0;
};

/**
 * @brief Factory for creating detectors
 *
 * Supports:
 *   - YOLOV8: YOLOv8 with TensorRT acceleration (real mode)
 *   - SIMULATION: SimDetector for Gazebo/ground-truth testing
 *   - RTDETR: RT-DETR transformer detector (planned)
 *   - OPENVINO: OpenVINO CPU inference (planned)
 */
class DetectorFactory {
public:
    enum class Type {
        YOLOV8,      // YOLOv8/YOLO-Pose with TensorRT (recommended)
        RTDETR,     // RT-DETR transformer-based (planned)
        OPENVINO,   // OpenVINO CPU fallback (planned)
        SIMULATION, // For Gazebo simulation / ground truth
    };

    /**
     * @brief Create a detector instance
     * @param type Type of detector to create
     * @return Unique pointer to detector, or nullptr on failure
     */
    static std::unique_ptr<IDetector> create(Type type);
};

}  // namespace rm_aiming
