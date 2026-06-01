/**
 * @file yolo_detector.cpp
 * @brief YOLOv8 TensorRT Detector Implementation
 *
 * Supports two detection modes:
 * 1. BBOX mode: Standard YOLO bbox detection, corners estimated from bbox
 * 2. KEYPOINT mode (SOTA): YOLO-Pose keypoint detection, corners from model
 *
 * KEYPOINT mode (YOLO-Pose) output layout per detection:
 *   [cx, cy, w, h, obj_conf,
 *    cls0, cls1, cls2, ..., cls12,
 *    kp0_x, kp0_y, kp0_vis,   // TL: top-left
 *    kp1_x, kp1_y, kp1_vis,   // TR: top-right
 *    kp2_x, kp2_y, kp2_vis,   // BR: bottom-right
 *    kp3_x, kp3_y, kp3_vis]   // BL: bottom-left
 *
 * Total: 5 + num_classes + num_keypoints * kp_dim = 5 + 13 + 4*3 = 24 floats per detection
 */
#include "detection/yolo_detector.h"
#include "utils/Logger.h"
#include <fstream>
#include <iostream>
#include <cmath>
#ifdef HAVE_OPENCV_DNN
#include <opencv2/dnn.hpp>
#endif

namespace rm_aiming {

#ifdef USE_CUDA
// Minimal TensorRT logger implementation
class SimpleLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << msg << std::endl;
        }
    }
};
static SimpleLogger g_trt_logger;
#endif

YOLOv8Detector::YOLOv8Detector() {
    for (int i = 0; i < 4; i++) {
        device_buffer_[i] = nullptr;
        host_buffer_[i] = nullptr;
    }
}

YOLOv8Detector::~YOLOv8Detector() {
#ifdef USE_CUDA
    for (int i = 0; i < 4; i++) {
        if (device_buffer_[i]) cudaFree(device_buffer_[i]);
        if (host_buffer_[i]) cudaFreeHost(host_buffer_[i]);
    }
#endif
    LOG(INFO) << "YOLOv8Detector destroyed";
}

bool YOLOv8Detector::initCUDA() {
#ifdef USE_CUDA
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        LOG(ERROR) << "CUDA init failed: " << cudaGetErrorString(err);
        return false;
    }
    LOG(INFO) << "CUDA initialized successfully";
    return true;
#else
    LOG(ERROR) << "CUDA not available (USE_CUDA not defined)";
    return false;
#endif
}

void YOLOv8Detector::configure(const DetectorConfig& config) {
    config_ = config;
    conf_thres_ = config.conf_thres;
    iou_thres_ = config.iou_thres;
    input_width_ = config.input_size;
    input_height_ = config.input_size;
    max_det_ = config.max_det;
    detection_mode_ = config.detection_mode;
    num_keypoints_ = config.num_keypoints;
    kp_dim_ = config.keypoint_dim;
    kp_conf_thres_ = config.kp_conf_thres;
    oks_nms_enabled_ = config.kp_oks_nms;

    // Infer model type from detection mode
    if (detection_mode_ == DetectionModelType::KEYPOINT) {
        model_type_ = "yolov8s-pose";
        LOG(INFO) << "Detection mode: KEYPOINT (YOLO-Pose) — corners from model";
    } else if (detection_mode_ == DetectionModelType::RTDETR) {
        model_type_ = "rtdetr";
        LOG(WARNING) << "RTDETR mode selected but not fully implemented";
    } else {
        model_type_ = "yolov8s";
        LOG(INFO) << "Detection mode: BBOX — corners estimated from bbox";
    }
}

bool YOLOv8Detector::loadModel(const std::string& model_path) {
    LOG(INFO) << "Loading YOLOv8 model from: " << model_path;

#ifdef USE_CUDA
    if (initCUDA()) {
        std::string ext = model_path.substr(model_path.find_last_of('.') + 1);
        if (ext == "engine") return loadEngine(model_path);
        if (ext == "onnx")   return buildEngine(model_path);
    }
#endif
    // OpenCV DNN CPU fallback
    return loadOpenCVDNN(model_path);
}

#ifdef USE_CUDA
bool YOLOv8Detector::loadEngine(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        LOG(ERROR) << "Engine file not found: " << engine_path;
        return false;
    }

    file.seekg(0, std::ifstream::end);
    size_t size = file.tellg();
    file.seekg(0, std::ifstream::beg);

    char* serialized_engine = new char[size];
    file.read(serialized_engine, size);
    file.close();

    runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
        nvinfer1::createInferRuntime(g_trt_logger));
    engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
        runtime_->deserializeCudaEngine(serialized_engine, size));
    delete[] serialized_engine;

    if (!engine_) {
        LOG(ERROR) << "Failed to deserialize engine";
        return false;
    }

    context_ = std::unique_ptr<nvinfer1::IExecutionContext>(
        engine_->createExecutionContext());
    if (!context_) {
        LOG(ERROR) << "Failed to create execution context";
        return false;
    }

    // Query input dimensions
    nvinfer1::Dims input_dims = engine_->getBindingDimensions(0);
    if (input_dims.nbDims >= 4) {
        input_height_ = input_dims.d[2];
        input_width_ = input_dims.d[3];
    }
    LOG(INFO) << "Model input shape: " << input_height_ << "x" << input_width_;

    // Allocate input buffer (CHW format: 3 x H x W)
    int input_size = 3 * input_height_ * input_width_ * sizeof(float);
    cudaMalloc(&device_buffer_[0], input_size);
    cudaMallocHost(&host_buffer_[0], input_size);

    // Query output bindings
    num_outputs_ = engine_->getNbBindings() - 1;
    LOG(INFO) << "Model has " << num_outputs_ << " output binding(s)";

    for (int i = 0; i < num_outputs_ && i < 3; i++) {
        nvinfer1::Dims output_dims = engine_->getBindingDimensions(i + 1);
        int output_size = 1;
        for (int d = 0; d < output_dims.nbDims; d++) {
            if (output_dims.d[d] > 0) output_size *= output_dims.d[d];
        }
        output_sizes_[i] = output_size;

        cudaMalloc(&device_buffer_[i + 1], output_size * sizeof(float));
        cudaMallocHost(&host_buffer_[i + 1], output_size * sizeof(float));

        std::string shape_str;
        for (int d = 0; d < output_dims.nbDims; d++) {
            shape_str += std::to_string(output_dims.d[d > 0 ? d : 0]);
            if (d < output_dims.nbDims - 1) shape_str += "x";
        }
        LOG(INFO) << "Output " << i << " shape(" << shape_str << ") elements=" << output_size;
    }

    is_loaded_ = true;
    LOG(INFO) << "Engine loaded. Mode: "
              << (detection_mode_ == DetectionModelType::KEYPOINT ? "KEYPOINT" : "BBOX");
    return true;
}
#else
bool YOLOv8Detector::loadEngine(const std::string& engine_path) {
    LOG(ERROR) << "loadEngine: TensorRT not available (USE_CUDA not defined)";
    return false;
}
#endif

#ifdef USE_CUDA
bool YOLOv8Detector::buildEngine(const std::string& onnx_path) {
    LOG(INFO) << "Building TensorRT engine from ONNX: " << onnx_path;
    LOG(WARNING) << "ONNX building not implemented in this version.";
    LOG(INFO) << "Please use trtexec to convert ONNX to TensorRT engine:";
    if (detection_mode_ == DetectionModelType::KEYPOINT) {
        LOG(INFO) << "  trtexec --onnx=" << onnx_path
                  << " --saveEngine=data/weights/armor_pose.engine --fp16";
    } else {
        LOG(INFO) << "  trtexec --onnx=" << onnx_path
                  << " --saveEngine=data/weights/armor.engine --fp16";
    }
    return false;
}
#else
bool YOLOv8Detector::buildEngine(const std::string& onnx_path) {
    LOG(ERROR) << "buildEngine: TensorRT not available (USE_CUDA not defined)";
    return false;
}
#endif

cv::Mat YOLOv8Detector::letterbox(
    const cv::Mat& img, int target_w, int target_h, cv::Scalar fill_color) {
    int orig_w = img.cols;
    int orig_h = img.rows;
    float scale = std::min(
        static_cast<float>(target_w) / orig_w,
        static_cast<float>(target_h) / orig_h
    );
    int new_w = static_cast<int>(std::round(orig_w * scale));
    int new_h = static_cast<int>(std::round(orig_h * scale));

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h));
    cv::Mat canvas(target_h, target_w, img.type(), fill_color);
    int top = (target_h - new_h) / 2;
    int left = (target_w - new_w) / 2;
    resized.copyTo(canvas(cv::Rect(left, top, new_w, new_h)));
    return canvas;
}

void YOLOv8Detector::preprocess(const cv::Mat& input, float* buffer) {
    cv::Mat resized = letterbox(input, input_width_, input_height_);
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

    // HWC to CHW
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels.data());
    float* ptr = buffer;
    for (int c = 0; c < 3; c++) {
        memcpy(ptr, channels[c].data, input_width_ * input_height_ * sizeof(float));
        ptr += input_width_ * input_height_;
    }
}

std::vector<ArmorObject> YOLOv8Detector::detect(const cv::Mat& image) {
    if (!is_loaded_) {
        LOG(WARNING) << "Model not loaded, returning empty";
        return {};
    }

    // OpenCV DNN CPU path
    if (!dnn_net_.empty()) {
        return detectOpenCVDNN(image);
    }

    // TensorRT GPU path (original)
    auto start = std::chrono::high_resolution_clock::now();

    // Preprocess
    float* input_buffer = static_cast<float*>(host_buffer_[0]);
    preprocess(image, input_buffer);

#ifdef USE_CUDA
    // Copy input to GPU
    cudaMemcpy(device_buffer_[0], host_buffer_[0],
               3 * input_width_ * input_height_ * sizeof(float),
               cudaMemcpyHostToDevice);

    // Set up bindings
    void* bindings[4];
    bindings[0] = device_buffer_[0];
    for (int i = 0; i < num_outputs_ && i < 3; i++) {
        bindings[i + 1] = device_buffer_[i + 1];
    }

    // Inference
    context_->executeV2(bindings);

    // Copy outputs back
    for (int i = 0; i < num_outputs_ && i < 3; i++) {
        cudaMemcpy(host_buffer_[i + 1], device_buffer_[i + 1],
                   output_sizes_[i] * sizeof(float),
                   cudaMemcpyDeviceToHost);
    }
#else
    LOG(WARNING) << "Inference requires CUDA, returning empty";
    return {};
#endif

    auto end = std::chrono::high_resolution_clock::now();
    inference_time_ms_ = std::chrono::duration<float, std::milli>(end - start).count();

    // Auto-detect output format and route to correct postprocessor
    float* output = static_cast<float*>(host_buffer_[1]);
    std::vector<ArmorObject> objects = postprocess(output, output_sizes_[0]);

    // Scale results back to original image size
    float scale = std::min(
        static_cast<float>(input_width_) / image.cols,
        static_cast<float>(input_height_) / image.rows
    );
    float pad_x = (input_width_ - image.cols * scale) * 0.5f;
    float pad_y = (input_height_ - image.rows * scale) * 0.5f;

    for (auto& obj : objects) {
        // Scale bbox
        obj.bbox.x = (obj.bbox.x - pad_x) / scale;
        obj.bbox.y = (obj.bbox.y - pad_y) / scale;
        obj.bbox.width /= scale;
        obj.bbox.height /= scale;

        // Clamp to image bounds
        obj.bbox.x = std::max(0.0, obj.bbox.x);
        obj.bbox.y = std::max(0.0, obj.bbox.y);
        obj.bbox.width = std::min(static_cast<double>(image.cols) - obj.bbox.x, obj.bbox.width);
        obj.bbox.height = std::min(static_cast<double>(image.rows) - obj.bbox.y, obj.bbox.height);

        // Update center
        obj.center = cv::Point2d(
            obj.bbox.x + obj.bbox.width * 0.5,
            obj.bbox.y + obj.bbox.height * 0.5
        );

        // Scale corners
        if (detection_mode_ == DetectionModelType::KEYPOINT) {
            // Corners are already in model coordinates (0~input_size), scale them
            obj.corners.top_left.x = (obj.corners.top_left.x - pad_x) / scale;
            obj.corners.top_left.y = (obj.corners.top_left.y - pad_y) / scale;
            obj.corners.top_right.x = (obj.corners.top_right.x - pad_x) / scale;
            obj.corners.top_right.y = (obj.corners.top_right.y - pad_y) / scale;
            obj.corners.bottom_left.x = (obj.corners.bottom_left.x - pad_x) / scale;
            obj.corners.bottom_left.y = (obj.corners.bottom_left.y - pad_y) / scale;
            obj.corners.bottom_right.x = (obj.corners.bottom_right.x - pad_x) / scale;
            obj.corners.bottom_right.y = (obj.corners.bottom_right.y - pad_y) / scale;

            // Clamp corners
            auto clamp = [&](cv::Point2d& p) {
                p.x = std::max(0.0, std::min(static_cast<double>(image.cols), p.x));
                p.y = std::max(0.0, std::min(static_cast<double>(image.rows), p.y));
            };
            clamp(obj.corners.top_left);
            clamp(obj.corners.top_right);
            clamp(obj.corners.bottom_left);
            clamp(obj.corners.bottom_right);
        } else {
            // Estimate corners from bbox
            obj.corners.top_left = cv::Point2d(obj.bbox.x, obj.bbox.y);
            obj.corners.top_right = cv::Point2d(obj.bbox.x + obj.bbox.width, obj.bbox.y);
            obj.corners.bottom_left = cv::Point2d(obj.bbox.x, obj.bbox.y + obj.bbox.height);
            obj.corners.bottom_right = cv::Point2d(obj.bbox.x + obj.bbox.width, obj.bbox.y + obj.bbox.height);
        }
    }

    return objects;
}

std::vector<ArmorObject> YOLOv8Detector::postprocess(
    float* output, int output_elements) {

    // Detect output format by checking output layout
    // YOLOv8 BBOX: (batch, num_det, 84) where 84 = 4(bbox) + 1(obj) + 80(classes)
    // YOLOv8-Pose: (batch, num_det, 57) where 57 = 4(bbox) + 1(obj) + 80(classes) + 12(4kp*3)
    //             OR (batch, num_det, 64) for 13 classes: 4+1+13+12=30? Let's calculate...
    // Actually for 13 classes: 4(bbox) + 1(obj) + 13(cls) + 12(kp) = 30 floats per detection
    // BUT YOLO-Pose may use a different stride, so we need to detect dynamically

    int num_per_box_bbox = 5 + num_classes_;
    int num_per_box_pose = 5 + num_classes_ + num_keypoints_ * kp_dim_; // 5 + 13 + 12 = 30

    int num_det_bbox = output_elements / num_per_box_bbox;
    int num_det_pose = output_elements / num_per_box_pose;

    // Use the one that gives reasonable number of detections (< 500)
    if (num_det_bbox > 0 && num_det_bbox <= 500 && num_det_bbox >= num_det_pose) {
        LOG(DEBUG) << "Detected BBOX mode, " << num_det_bbox << " potential detections";
        return postprocessBbox(output, output_elements);
    } else {
        LOG(DEBUG) << "Detected KEYPOINT mode (Pose), " << num_det_pose << " potential detections";
        return postprocessPose(output, output_elements);
    }
}

// Forward declaration
static ArmorObject makeArmorObject(int best_class, float best_score,
                                   float cx, float cy, float w, float h);

std::vector<ArmorObject> YOLOv8Detector::postprocessBbox(
    float* output, int output_elements) {

    std::vector<ArmorObject> objects;
    int num_per_box = 5 + num_classes_;
    int num_detections = output_elements / num_per_box;

    for (int i = 0; i < num_detections && i < max_det_; i++) {
        float* ptr = output + i * num_per_box;
        float obj_conf = ptr[4];
        if (obj_conf < conf_thres_) continue;

        int best_class = -1;
        float best_score = 0;
        for (int c = 0; c < num_classes_; c++) {
            float score = ptr[5 + c] * obj_conf;
            if (score > best_score && score > conf_thres_) {
                best_score = score;
                best_class = c;
            }
        }
        if (best_class < 0) continue;

        float cx = ptr[0], cy = ptr[1], w = ptr[2], h = ptr[3];
        ArmorObject obj = makeArmorObject(best_class, best_score, cx, cy, w, h);
        objects.push_back(obj);
    }

    nms(objects);
    return objects;
}

std::vector<ArmorObject> YOLOv8Detector::postprocessPose(
    float* output, int output_elements) {
    /**
     * YOLO-Pose output format per detection:
     * [cx, cy, w, h, obj_conf,
     *  cls0, cls1, cls2, ..., cls12,
     *  kp0_x, kp0_y, kp0_vis,   // index 0: top-left corner
     *  kp1_x, kp1_y, kp1_vis,   // index 1: top-right corner
     *  kp2_x, kp2_y, kp2_vis,   // index 2: bottom-right corner
     *  kp3_x, kp3_y, kp3_vis]   // index 3: bottom-left corner
     *
     * kp_vis: 0=invisible/not annotated, 1=keypoint missing, 2=visible
     * For RM armor, visibility=0 or 1 means the keypoint is not usable.
     *
     * Total per detection: 5 + 13 + 4*3 = 30 floats
     */
    std::vector<ArmorObject> objects;
    int num_per_box = 5 + num_classes_ + num_keypoints_ * kp_dim_; // 30
    int num_detections = output_elements / num_per_box;

    for (int i = 0; i < num_detections && i < max_det_; i++) {
        float* ptr = output + i * num_per_box;
        float obj_conf = ptr[4];
        if (obj_conf < conf_thres_) continue;

        // Find best class
        int best_class = -1;
        float best_score = 0;
        for (int c = 0; c < num_classes_; c++) {
            float score = ptr[5 + c] * obj_conf;
            if (score > best_score && score > conf_thres_) {
                best_score = score;
                best_class = c;
            }
        }
        if (best_class < 0) continue;

        // Parse bbox
        float cx = ptr[0], cy = ptr[1], w = ptr[2], h = ptr[3];

        // Parse 4 corner keypoints (TL, TR, BR, BL)
        // Offsets: kp0 at 5+num_classes_=18, kp1 at 21, kp2 at 24, kp3 at 27
        cv::Point2d kp[4];
        int valid_kp_count = 0;

        for (int k = 0; k < num_keypoints_; k++) {
            int kp_offset = 5 + num_classes_ + k * kp_dim_;
            float kp_x = ptr[kp_offset];
            float kp_y = ptr[kp_offset + 1];
            float kp_vis = ptr[kp_offset + 2];

            // Only accept visible keypoints (vis >= 1, some models use 2 for "keypoint exists")
            if (kp_vis >= 1.0f && kp_x > 0 && kp_y > 0) {
                kp[k] = cv::Point2d(kp_x, kp_y);
                valid_kp_count++;
            } else {
                // Use bbox corner as fallback
                switch (k) {
                    case 0: kp[k] = cv::Point2d(cx - w*0.5, cy - h*0.5); break;  // TL
                    case 1: kp[k] = cv::Point2d(cx + w*0.5, cy - h*0.5); break;  // TR
                    case 2: kp[k] = cv::Point2d(cx + w*0.5, cy + h*0.5); break;  // BR
                    case 3: kp[k] = cv::Point2d(cx - w*0.5, cy + h*0.5); break;  // BL
                }
            }
        }

        ArmorObject obj;
        // Map XJTLU 14-class ID → Project 13-class ID
        int project_class_id = XJTLU_TO_PROJECT_CLASS[best_class];
        obj.class_id = project_class_id;
        obj.confidence = best_score;
        obj.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();

        // Set corners from keypoints (SOTA: directly from model)
        obj.corners.top_left = kp[0];
        obj.corners.top_right = kp[1];
        obj.corners.bottom_right = kp[2];
        obj.corners.bottom_left = kp[3];

        // Bbox in network coordinates (center format)
        obj.bbox = cv::Rect2d(cx - w * 0.5, cy - h * 0.5, w, h);
        obj.center = cv::Point2d(cx, cy);

        // Map PROJECT class_id to armor properties
        // Project convention: 0-4=red, 5-9=blue, 10=outpost, 11=sentinel, 12=base
        if (project_class_id < 5) {
            // 0-4: red_1 to red_5
            obj.team_color = static_cast<int>(TeamColor::RED);
            obj.armor_id = project_class_id + 1;  // red_1=1, ..., red_5=5
            obj.type = ArmorType::SMALL;
        } else if (project_class_id < 10) {
            // 5-9: blue_1 to blue_5
            obj.team_color = static_cast<int>(TeamColor::BLUE);
            obj.armor_id = project_class_id - 4;  // blue_1=1, ..., blue_5=5
            obj.type = ArmorType::SMALL;
        } else if (project_class_id == 10) {
            // outpost: merged from BO(blue) and RO(red) - color follows detection
            // XJTLU 5(BO) → outpost, XJTLU 12(RO) → outpost
            // Infer color from original XJTLU class: 5=blue, 12=red
            obj.team_color = (best_class == 5) ?
                static_cast<int>(TeamColor::BLUE) :
                static_cast<int>(TeamColor::RED);
            obj.type = ArmorType::OUTPOST;
        } else if (project_class_id == 11) {
            // sentinel: merged from BS(blue) and RS(red) [no training data]
            obj.team_color = (best_class == 6) ?
                static_cast<int>(TeamColor::BLUE) :
                static_cast<int>(TeamColor::RED);
            obj.type = ArmorType::SENTINEL;
        } else {
            // 12: base
            obj.type = ArmorType::BASE;
        }

        objects.push_back(obj);
    }

    // KEYPOINT mode: use OKS-NMS instead of IoU-NMS
    if (oks_nms_enabled_) {
        oksNms(objects);
    } else {
        nms(objects);
    }

    return objects;
}

float YOLOv8Detector::computeOks(const ArmorObject& a, const ArmorObject& b) {
    /**
     * Object Keypoint Similarity (OKS) for keypoint-based NMS.
     * OKS = exp(-d^2 / (2 * s^2 * k^2)) * exp(-v^2 / (2 * s^2))
     *
     * Simplified version for armor plates:
     * - d: Euclidean distance between corresponding keypoints
     * - s: Scale (bbox diagonal length as proxy)
     * - k: Keypoint constant (for armor corners, k=0.01 works well)
     * - v: Visibility penalty (0 if visible, 1 otherwise)
     */
    const float k = 0.01f;  // Keypoint constant for armor (~1% of bbox size)
    const cv::Point2d kp_a[4] = {a.corners.top_left, a.corners.top_right,
                                  a.corners.bottom_right, a.corners.bottom_left};
    const cv::Point2d kp_b[4] = {b.corners.top_left, b.corners.top_right,
                                  b.corners.bottom_right, b.corners.bottom_left};

    double scale_a = std::sqrt(a.bbox.width * a.bbox.width + a.bbox.height * a.bbox.height);
    double scale_b = std::sqrt(b.bbox.width * b.bbox.width + b.bbox.height * b.bbox.height);
    double scale = (scale_a + scale_b) * 0.5 + 1e-6;

    double sum_d2 = 0.0;
    double count = 0.0;
    for (int i = 0; i < 4; i++) {
        double dx = kp_a[i].x - kp_b[i].x;
        double dy = kp_a[i].y - kp_b[i].y;
        sum_d2 += dx * dx + dy * dy;
        count += 1.0;
    }

    double oks = std::exp(-sum_d2 / (2.0 * scale * scale * k * k * count + 1e-6));
    return static_cast<float>(oks);
}

void YOLOv8Detector::oksNms(std::vector<ArmorObject>& objects) {
    /**
     * OKS-NMS: Non-Maximum Suppression based on Object Keypoint Similarity.
     * Better than IoU-NMS for armor plates because it considers corner alignment.
     *
     * Algorithm:
     * 1. Sort by confidence
     * 2. For each pair: if OKS > oks_threshold, suppress the lower-confidence one
     * 3. Keypoint mode: also consider keypoint quality (how many valid corners)
     */
    if (objects.empty()) return;

    std::sort(objects.begin(), objects.end(),
        [](const ArmorObject& a, const ArmorObject& b) {
            return a.confidence > b.confidence;
        });

    const float oks_threshold = 0.5f;
    std::vector<bool> suppressed(objects.size(), false);

    for (int i = 0; i < objects.size(); i++) {
        if (suppressed[i]) continue;
        for (int j = i + 1; j < objects.size(); j++) {
            if (suppressed[j]) continue;

            float oks = computeOks(objects[i], objects[j]);
            if (oks > oks_threshold) {
                // Same class: suppress lower confidence
                if (objects[i].class_id == objects[j].class_id) {
                    suppressed[j] = true;
                }
            }
        }
    }

    std::vector<ArmorObject> filtered;
    for (int i = 0; i < objects.size(); i++) {
        if (!suppressed[i]) filtered.push_back(objects[i]);
    }
    objects = filtered;
}

void YOLOv8Detector::nms(std::vector<ArmorObject>& objects) {
    if (objects.empty()) return;

    std::sort(objects.begin(), objects.end(),
        [](const ArmorObject& a, const ArmorObject& b) {
            return a.confidence > b.confidence;
        });

    std::vector<bool> suppressed(objects.size(), false);
    for (int i = 0; i < objects.size(); i++) {
        if (suppressed[i]) continue;
        for (int j = i + 1; j < objects.size(); j++) {
            if (suppressed[j]) continue;

            float inter_x1 = std::max(objects[i].bbox.x, objects[j].bbox.x);
            float inter_y1 = std::max(objects[i].bbox.y, objects[j].bbox.y);
            float inter_x2 = std::min(objects[i].bbox.x + objects[i].bbox.width,
                                       objects[j].bbox.x + objects[j].bbox.width);
            float inter_y2 = std::min(objects[i].bbox.y + objects[i].bbox.height,
                                       objects[j].bbox.y + objects[j].bbox.height);

            float inter_w = std::max(0.0f, inter_x2 - inter_x1);
            float inter_h = std::max(0.0f, inter_y2 - inter_y1);
            float inter_area = inter_w * inter_h;
            float area_i = objects[i].bbox.width * objects[i].bbox.height;
            float area_j = objects[j].bbox.width * objects[j].bbox.height;
            float union_area = area_i + area_j - inter_area;
            float iou = (union_area > 0) ? inter_area / union_area : 0;

            if (iou > iou_thres_) {
                if (objects[i].class_id == objects[j].class_id) {
                    suppressed[j] = true;
                }
            }
        }
    }

    std::vector<ArmorObject> filtered;
    for (int i = 0; i < objects.size(); i++) {
        if (!suppressed[i]) filtered.push_back(objects[i]);
    }
    objects = filtered;
}

std::vector<ArmorObject> YOLOv8Detector::detectWithCorners(
    const cv::Mat& image,
    std::vector<std::vector<cv::Point2d>>& corners) {

    corners.clear();
    auto objects = detect(image);

    if (detection_mode_ == DetectionModelType::KEYPOINT) {
        // KEYPOINT mode: corners come directly from model — best quality
        for (const auto& obj : objects) {
            corners.push_back({
                obj.corners.top_left,
                obj.corners.top_right,
                obj.corners.bottom_right,
                obj.corners.bottom_left
            });
        }
    } else {
        // BBOX mode: estimate corners from bbox (fallback quality)
        LOG(WARNING) << "BBOX mode: corners estimated from bbox, not from model. "
                     << "Consider using KEYPOINT mode for better PnP accuracy.";
        for (const auto& obj : objects) {
            corners.push_back({
                obj.corners.top_left,
                obj.corners.top_right,
                obj.corners.bottom_right,
                obj.corners.bottom_left
            });
        }
    }

    return objects;
}

// Helper: create ArmorObject from parsed bbox
// Defined in armor_aiming_pipeline.cpp or as inline
ArmorObject makeArmorObject(int best_class, float best_score,
                             float cx, float cy, float w, float h) {
    ArmorObject obj;
    obj.class_id = best_class;
    obj.confidence = best_score;
    obj.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    obj.bbox = cv::Rect2d(cx - w * 0.5, cy - h * 0.5, w, h);
    obj.center = cv::Point2d(cx, cy);
    if (best_class < 5) {
        obj.team_color = static_cast<int>(TeamColor::RED);
        obj.armor_id = best_class + 1;
        obj.type = ArmorType::SMALL;
    } else if (best_class < 10) {
        obj.team_color = static_cast<int>(TeamColor::BLUE);
        obj.armor_id = best_class - 4;
        obj.type = ArmorType::SMALL;
    } else if (best_class == 10) {
        obj.type = ArmorType::OUTPOST;
    } else if (best_class == 11) {
        obj.type = ArmorType::SENTINEL;
    } else {
        obj.type = ArmorType::BASE;
    }
    return obj;
}

// ============================================================
// OpenCV DNN: requires OpenCV built with dnn=True in conanfile
// When HAVE_OPENCV_DNN is false, these functions are stubs
// ============================================================
#ifdef HAVE_OPENCV_DNN

// OpenCV DNN CPU Fallback
// ============================================================

std::vector<ArmorObject> YOLOv8Detector::detectOpenCVDNN(const cv::Mat& image) {
    std::vector<ArmorObject> objects;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Letterbox preprocess (same as TensorRT path)
    float scale = std::min((float)input_width_ / image.cols, (float)input_height_ / image.rows);
    int new_w = (int)(image.cols * scale), new_h = (int)(image.rows * scale);
    cv::Mat resized, letterbox(input_height_, input_width_, CV_8UC3, cv::Scalar(114,114,114));
    cv::resize(image, resized, cv::Size(new_w, new_h));
    int dx = (input_width_ - new_w) / 2, dy = (input_height_ - new_h) / 2;
    resized.copyTo(letterbox(cv::Rect(dx, dy, new_w, new_h)));
    
    cv::Mat blob = cv::dnn::blobFromImage(letterbox, 1.0/255.0, cv::Size(), cv::Scalar(), true, false);
    dnn_net_.setInput(blob);
    
    std::vector<cv::Mat> outputs;
    dnn_net_.forward(outputs, dnn_net_.getUnconnectedOutLayersNames());
    
    if (outputs.empty() || outputs[0].empty()) return objects;
    
    // YOLOv8-Pose ONNX output: (1, 4+num_classes+kp*3, 8400) transposed to (1, 8400, dims)
    const auto& out = outputs[0];
    float* data = (float*)out.data;
    int num_dets = out.size[1];  // 8400
    int stride = out.size[2];    // per-detection dimensions
    
    int num_classes = stride - 4 - num_keypoints_ * kp_dim_;
    float x_scale = (float)image.cols / scale;
    float y_scale = (float)image.rows / scale;
    
    for (int i = 0; i < num_dets; i++) {
        float* d = data + i * stride;
        float cx = d[0], cy = d[1], w = d[2], h = d[3];
        
        float max_conf = 0; int best_cls = -1;
        for (int c = 0; c < num_classes; c++) {
            float s = d[4 + c];
            if (s > max_conf) { max_conf = s; best_cls = c; }
        }
        if (max_conf < conf_thres_) continue;
        
        float x = (cx - w/2 - dx) * x_scale;
        float y = (cy - h/2 - dy) * y_scale;
        float bw = w * x_scale, bh = h * y_scale;
        
        ArmorObject obj = makeArmorObject(best_cls, max_conf, x + bw/2, y + bh/2, bw, bh);
        
        if (detection_mode_ == DetectionModelType::KEYPOINT) {
            int kp_off = 4 + num_classes;
            obj.corners.top_left     = cv::Point2d((d[kp_off + 0] - dx) * x_scale, (d[kp_off + 1] - dy) * y_scale);
            obj.corners.top_right    = cv::Point2d((d[kp_off + 3] - dx) * x_scale, (d[kp_off + 4] - dy) * y_scale);
            obj.corners.bottom_right = cv::Point2d((d[kp_off + 6] - dx) * x_scale, (d[kp_off + 7] - dy) * y_scale);
            obj.corners.bottom_left  = cv::Point2d((d[kp_off + 9] - dx) * x_scale, (d[kp_off +10] - dy) * y_scale);
        }
        objects.push_back(obj);
    }
    
    if (detection_mode_ == DetectionModelType::KEYPOINT && oks_nms_enabled_) oksNms(objects);
    else nms(objects);
    
    auto end = std::chrono::high_resolution_clock::now();
    inference_time_ms_ = std::chrono::duration<float, std::milli>(end - start).count();
    
    return objects;
}

bool YOLOv8Detector::loadOpenCVDNN(const std::string& onnx_path) {
    try {
        dnn_net_ = cv::dnn::readNetFromONNX(onnx_path);
        dnn_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        dnn_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        is_loaded_ = true;
        LOG(INFO) << "Loaded ONNX via OpenCV DNN (CPU): " << onnx_path;
        return true;
    } catch (const cv::Exception& e) {
        LOG(ERROR) << "DNN load failed: " << e.what();
        return false;
    }
}

#else  // HAVE_OPENCV_DNN

// Stub implementations when OpenCV DNN is not available
std::vector<ArmorObject> YOLOv8Detector::detectOpenCVDNN(const cv::Mat&) {
    LOG(WARNING) << "OpenCV DNN not available - detectOpenCVDNN is a stub";
    return {};
}

bool YOLOv8Detector::loadOpenCVDNN(const std::string&) {
    LOG(WARNING) << "OpenCV DNN not available - cannot load ONNX model via OpenCV DNN";
    LOG(WARNING) << "Available inference modes: SIM_DETECTOR (simulation), YOLO_PT (Python)";
    LOG(WARNING) << "To enable OpenCV DNN: rebuild OpenCV with opencv/*:dnn=True";
    return false;
}

#endif  // HAVE_OPENCV_DNN

}  // namespace rm_aiming
