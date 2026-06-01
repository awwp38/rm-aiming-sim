/**
 * @file detector_factory.cpp
 * @brief Detector factory implementation
 *
 * Supported backends:
 *   - YOLOV8: YOLOv8/YOLO-Pose with TensorRT (recommended)
 *   - RTDETR: RT-DETR transformer detector (planned)
 *   - OPENVINO: OpenVINO CPU inference (planned)
 *   - SIMULATION: SimDetector for Gazebo/ground truth
 */
#include "detection/detector.h"
#include "detection/yolo_detector.h"
#include "detection/sim_detector.h"
#include "utils/Logger.h"

namespace rm_aiming {

std::unique_ptr<IDetector> DetectorFactory::create(Type type) {
    switch (type) {
        case Type::YOLOV8: {
#ifdef USE_TENSORRT
            return std::make_unique<YOLOv8Detector>();
#else
            LOG(WARNING) << "TensorRT not available, cannot create YOLOv8Detector";
            return nullptr;
#endif
        }
        case Type::SIMULATION:
            return std::make_unique<SimDetector>();
        case Type::RTDETR:
            LOG(WARNING) << "RTDETR detector not implemented yet. "
                         << "Use YOLOV8 (KEYPOINT mode) for SOTA performance.";
            return nullptr;
        case Type::OPENVINO:
            LOG(WARNING) << "OpenVINO detector not implemented yet. "
                         << "Use YOLOV8 with OpenVINO export for CPU inference.";
            return nullptr;
        default:
            LOG(ERROR) << "Unknown detector type";
            return nullptr;
    }
}

}  // namespace rm_aiming
