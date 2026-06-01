/**
 * @file yolo_detector.h
 * @brief YOLOv8 armor plate detector implementation with TensorRT
 *
 * SOTA Features:
 * - YOLO-Pose keypoint detection (4 armor corners directly → best PnP accuracy)
 * - Standard bbox detection mode (fallback)
 * - TensorRT INT8/FP16 acceleration
 * - Batch inference support
 * - OKS-NMS for keypoint mode (better than IoU-NMS for overlapping detections)
 */
#pragma once

#include "detection/detector.h"
#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <NvInfer.h>
#endif
#include <memory>
#include <vector>

namespace rm_aiming {

/**
 * @brief YOLOv8 TensorRT Detector for armor plates
 *
 * Supported models and modes:
 * - YOLOv8n/s/m/l/x (standard bbox detection, BBOX mode)
 * - YOLOv8-Pose (keypoint detection, KEYPOINT mode) ← SOTA recommended
 * - RT-DETR (planned, RTDETR mode)
 *
 * KEYPOINT mode output format (per detection):
 *   [cx, cy, w, h, obj_conf, cls0_score, cls1_score, ...,
 *    kp0_x, kp0_y, kp0_vis, kp1_x, kp1_y, kp1_vis,
 *    kp2_x, kp2_y, kp2_vis, kp3_x, kp3_y, kp3_vis]
 *
 * BBOX mode output format (per detection):
 *   [cx, cy, w, h, obj_conf, cls0_score, cls1_score, ...]
 *
 * Deployment:
 * 1. Train with ultralytics: model = YOLOv8s-pose
 * 2. Export to ONNX: model.export(format="onnx")
 * 3. Convert to TensorRT: trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
 */
class YOLOv8Detector : public IDetector {
public:
    YOLOv8Detector();
    ~YOLOv8Detector() override;

    // IDetector interface
    bool loadModel(const std::string& model_path) override;
    std::vector<ArmorObject> detect(const cv::Mat& image) override;
    std::vector<ArmorObject> detectWithCorners(
        const cv::Mat& image,
        std::vector<std::vector<cv::Point2d>>& corners
    ) override;
    bool isLoaded() const override { return is_loaded_; }
    float getLastInferenceTime() const override { return inference_time_ms_; }
    std::string getName() const override { return "YOLOv8Detector"; }
    void configure(const DetectorConfig& config) override;
    DetectionModelType getDetectionMode() const override { return detection_mode_; }

    /**
     * @brief Set confidence threshold for bbox detection
     */
    void setConfThres(float thres) { conf_thres_ = thres; }

    /**
     * @brief Set IoU threshold for NMS (BBOX mode) or OKS-NMS (KEYPOINT mode)
     */
    void setIouThres(float thres) { iou_thres_ = thres; }

    /**
     * @brief Set keypoint confidence threshold (KEYPOINT mode only)
     */
    void setKpConfThres(float thres) { kp_conf_thres_ = thres; }

    /**
     * @brief Get detection mode
     */
    const std::string& getModelType() const { return model_type_; }

private:
    // TensorRT components (only available with USE_CUDA)
#ifdef USE_CUDA
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
#endif

    // Buffers
    void* device_buffer_[4];  // Input + 3 outputs
    float* host_buffer_[4];

    // Model info
    int input_width_ = 640;
    int input_height_ = 640;
    int num_classes_ = 14;  // 14 classes (XJTLU dataset):
                             //   0-4: blue_1-5,  5: outpost(blue),  6: sentinel(blue)
                             //   7-11: red_1-5, 12: outpost(red),  13: sentinel(red)
                             // Inference mapping: XJTLU 14-class → Project 13-class
                             //   XJTLU 0-4(B1-B5) → Project 5-9(blue_1-5)
                             //   XJTLU 5(BO) → Project 10(outpost)
                             //   XJTLU 6(BS) → Project 11(sentinel) [no training data]
                             //   XJTLU 7-11(R1-R5) → Project 0-4(red_1-5)
                             //   XJTLU 12(RO) → Project 10(outpost)
                             //   XJTLU 13(RS) → Project 11(sentinel) [no training data]
    static constexpr int XJTLU_TO_PROJECT_CLASS[14] = {
        // XJTLU class id → Project class id
        //  0: B1 → blue_1(5)
        5,
        //  1: B2 → blue_2(6)
        6,
        //  2: B3 → blue_3(7)
        7,
        //  3: B4 → blue_4(8)
        8,
        //  4: B5 → blue_5(9)
        9,
        //  5: BO(blue outpost) → outpost(10)
        10,
        //  6: BS(blue sentinel) → sentinel(11) [no data in XJTLU]
        11,
        //  7: R1 → red_1(0)
        0,
        //  8: R2 → red_2(1)
        1,
        //  9: R3 → red_3(2)
        2,
        // 10: R4 → red_4(3)
        3,
        // 11: R5 → red_5(4)
        4,
        // 12: RO(red outpost) → outpost(10)
        10,
        // 13: RS(red sentinel) → sentinel(11) [no data in XJTLU]
        11,
    };
    int num_outputs_ = 1;
    int output_sizes_[3] = {0, 0, 0};
    int max_det_ = 10;

    // Detection mode: BBOX or KEYPOINT (YOLO-Pose)
    DetectionModelType detection_mode_ = DetectionModelType::KEYPOINT;

    // Keypoint-specific parameters (for KEYPOINT mode)
    int num_keypoints_ = 4;   // 4 corners: TL, TR, BR, BL
    int kp_dim_ = 3;          // x, y, visibility per keypoint
    float kp_conf_thres_ = 0.3f;
    bool oks_nms_enabled_ = true;

    // Model type string (e.g., "yolov8s", "yolov8s-pose")
    std::string model_type_ = "yolov8s-pose";

    // State
    bool is_loaded_ = false;
    float inference_time_ms_ = 0.0f;
    float conf_thres_ = 0.5f;
    float iou_thres_ = 0.4f;
#ifdef HAVE_OPENCV_DNN
    cv::dnn::Net dnn_net_;
#endif

    // Config
    DetectorConfig config_;

    // Private methods
    bool initCUDA();
    bool buildEngine(const std::string& onnx_path);
    bool loadEngine(const std::string& engine_path);
    bool loadOpenCVDNN(const std::string& onnx_path);
    std::vector<ArmorObject> detectOpenCVDNN(const cv::Mat& image);
    void preprocess(const cv::Mat& input, float* buffer);

    // BBOX mode postprocess
    std::vector<ArmorObject> postprocessBbox(float* output, int output_elements);

    // KEYPOINT mode postprocess (YOLO-Pose)
    std::vector<ArmorObject> postprocessPose(float* output, int output_elements);

    // Unified postprocess — auto-detects mode
    std::vector<ArmorObject> postprocess(float* output, int output_elements);

    // OKS-NMS for KEYPOINT mode (Object Keypoint Similarity)
    // Better than IoU-NMS for overlapping armor detections
    void oksNms(std::vector<ArmorObject>& objects);

    // Helper methods
    cv::Mat letterbox(const cv::Mat& img, int target_width, int target_height,
                      cv::Scalar fill_color = cv::Scalar(114, 114, 114));
    void nms(std::vector<ArmorObject>& objects);
    float computeOks(const ArmorObject& a, const ArmorObject& b);
    cv::Rect2d scaleBox(const cv::Rect2d& box, float scale_x, float scale_y,
                        int orig_w, int orig_h);
};

}  // namespace rm_aiming
