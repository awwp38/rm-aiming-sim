/**
 * @file types.h
 * @brief Common type definitions for RM Armor Aiming System
 * @author RoboMaster Vision Team
 * @version 1.0
 */
#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <memory>
#include <chrono>
#include <opencv2/opencv.hpp>

namespace rm_aiming {

// ============================================================
// Enumerations
// ============================================================

enum class TeamColor : uint8_t {
    RED = 0,
    BLUE = 1,
    UNKNOWN = 2
};

enum class ArmorType : uint8_t {
    SMALL = 0,    // Standard armor plate (140x125mm)
    LARGE = 1,    // Large armor plate (230x125mm) — same as HERO
    HERO = 1,     // Hero robot armor (same size as LARGE, 230x125mm)
    OUTPOST = 2,
    SENTINEL = 3,
    BASE = 4,
    UNKNOWN = 5
};

enum class DetectionMode : uint8_t {
    SIMULATION = 0,   // Gazebo simulation
    REALTIME = 1,     // Real camera
    RECORDING = 2      // Video file
};

/**
 * @brief Detection model architecture type
 *
 * KEYPOINT mode outputs 4 armor corners directly → higher PnP accuracy
 * BBOX mode outputs bounding boxes → corners estimated from bbox center
 */
enum class DetectionModelType : uint8_t {
    BBOX = 0,        // Standard YOLO bbox detection (current default)
    KEYPOINT = 1,    // YOLO-Pose keypoint detection (SOTA, recommended)
    RTDETR = 2       // RT-DETR transformer-based detection
};

enum class ControlMode : uint8_t {
    MANUAL = 0,       // Human control
    AUTO_AIM = 1,     // Auto targeting
    ANTI_TOP = 2,     // Anti-aircraft mode
    LOCKED = 3        // Target locked
};

// ============================================================
// Data Structures
// ============================================================

/**
 * @brief 4 corners of a detected armor plate
 */
struct ArmorCorners {
    cv::Point2d top_left;
    cv::Point2d top_right;
    cv::Point2d bottom_left;
    cv::Point2d bottom_right;

    std::vector<cv::Point2d> toVector() const {
        return {top_left, top_right, bottom_right, bottom_left};
    }

    cv::Point2d center() const {
        return cv::Point2d(
            (top_left.x + bottom_right.x) * 0.5,
            (top_left.y + bottom_right.y) * 0.5
        );
    }
};

/**
 * @brief Single armor plate detection result
 */
struct ArmorObject {
    int class_id;              // 0-11: armor ID, 12: sentinel, 13: base
    int team_color;             // 0=RED, 1=BLUE
    int armor_id;               // 1-5 for standard armor plates
    ArmorType type;             // SMALL/LARGE/OUTPOST/SENTINEL/BASE

    cv::Rect2d bbox;            // Detection bounding box
    ArmorCorners corners;       // 4 corners (for PnP)
    cv::Point2d center;         // Center point

    float confidence;           // Detection confidence [0, 1]
    uint64_t timestamp;         // Detection timestamp (us)

    // Embedding vector for ReID
    cv::Mat embedding;

    ArmorObject() : class_id(-1), team_color(-1), armor_id(-1),
                    type(ArmorType::UNKNOWN), confidence(0.0f), timestamp(0) {}
};

/**
 * @brief Tracked target with prediction
 */
struct TrackedTarget {
    int track_id;               // Unique track ID
    int armor_id;               // Armor number (1-5)
    int team_color;             // 0=RED, 1=BLUE
    ArmorType type;             // Armor type

    // ===== 2D pixel state (legacy, for reference) =====
    cv::Point2d position;       // Current filtered position (pixels)
    cv::Point2d velocity;      // Current velocity (pixels/frame)
    cv::Point2d acceleration;   // Current acceleration

    // Predicted state (pixel)
    cv::Point2d predicted_position;  // Position after prediction_horizon
    cv::Point2d predicted_velocity;

    // ===== 3D world state (for 3D EKF, P0 upgrade) =====
    cv::Point3f position_3d;       // Vehicle rotation center in world (meters)
    cv::Point3f velocity_3d;       // 3D velocity (m/s)
    float yaw;                     // Vehicle yaw (rad)
    float yaw_velocity;            // Yaw angular velocity (rad/s)
    float rotation_radius;         // Rotation radius (short axis, meters)
    int armor_count;               // Number of armor plates (2 or 4)

    // Measured values from latest PnP (for 3D EKF observation)
    float measured_distance;       // Distance from camera (m)
    float measured_pitch;          // Pitch angle (rad)
    float measured_yaw;            // Yaw angle (rad)

    // Armor corners for PnP solving (most recent valid detection)
    ArmorCorners corners;       // 4 corner points in image coords
    cv::Rect2d bbox;           // Detection bounding box
    bool corners_valid;        // Whether corners are available

    // Angle (from PnP, gimbal coordinates)
    float pitch_angle;         // Pitch angle (rad)
    float yaw_angle;           // Yaw angle (rad)

    // Track quality
    float confidence;
    int hits;                  // Number of detections matched
    int age;                   // Total frames since first detection
    int time_since_update;     // Frames since last update
    bool is_confirmed;         // Confirmed after min_hits

    uint64_t last_seen;       // Last seen timestamp
    uint64_t first_seen;      // First seen timestamp

    TrackedTarget() : track_id(-1), armor_id(-1), team_color(-1),
                      type(ArmorType::UNKNOWN), confidence(0.0f),
                      hits(0), age(0), time_since_update(0),
                      is_confirmed(false), corners_valid(false),
                      last_seen(0), first_seen(0),
                      yaw(0), yaw_velocity(0), rotation_radius(0), armor_count(4),
                      measured_distance(0), measured_pitch(0), measured_yaw(0) {}
};

/**
 * @brief Gimbal control command
 */
struct GimbalCommand {
    float pitch_target;        // Target pitch angle (rad)
    float yaw_target;          // Target yaw angle (rad)
    float pitch_velocity;      // Target pitch angular velocity (rad/s)
    float yaw_velocity;        // Target yaw angular velocity (rad/s)

    bool shoot_request;        // Request to fire
    bool auto_aim_mode;        // Auto aim enabled

    uint64_t timestamp;
};

/**
 * @brief 3D position in space
 */
struct Point3D {
    float x, y, z;             // meters

    Point3D() : x(0), y(0), z(0) {}
    Point3D(float _x, float _y, float _z) : x(_x), y(_y), z(_z) {}

    cv::Point3f toCvPoint3f() const { return cv::Point3f(x, y, z); }

    Point3D operator+(const Point3D& other) const {
        return Point3D(x + other.x, y + other.y, z + other.z);
    }

    Point3D operator-(const Point3D& other) const {
        return Point3D(x - other.x, y - other.y, z - other.z);
    }

    Point3D operator*(float scalar) const {
        return Point3D(x * scalar, y * scalar, z * scalar);
    }

    float distanceTo(const Point3D& other) const {
        float dx = x - other.x;
        float dy = y - other.y;
        float dz = z - other.z;
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    }
};

/**
 * @brief Gimbal state feedback
 */
struct GimbalState {
    float pitch_angle;          // Current pitch (rad)
    float yaw_angle;            // Current yaw (rad)
    float pitch_velocity;       // Current pitch velocity (rad/s)
    float yaw_velocity;         // Current yaw velocity (rad/s)

    uint64_t timestamp;
};

// ============================================================
// Configuration Structures
// ============================================================

struct DetectorConfig {
    std::string model_path;
    std::string onnx_path;
    std::string model_type = "yolov8s";
    float conf_thres = 0.5f;
    float iou_thres = 0.4f;
    int input_size = 640;
    int max_det = 10;
    std::string device = "cuda:0";
    bool fp16 = true;
    bool int8 = false;

    // ========== YOLO-Pose 专用配置 ==========
    // 检测模式: BBOX(标准边界框) / KEYPOINT(关键点,SOTA推荐) / RTDETR
    DetectionModelType detection_mode = DetectionModelType::KEYPOINT;

    // 关键点检测专用参数
    int num_keypoints = 4;       // 装甲板4角点: TL, TR, BR, BL
    int keypoint_dim = 3;        // 每个关键点: x, y, visibility (0/1/2)
    float kp_conf_thres = 0.3f; // 关键点置信度阈值
    bool kp_oks_nms = true;     // 是否使用 OKS-NMS 替代 IoU-NMS
    float oks_giou_lambda = 0.5f; // OKS-NMS 中 bbox 与 keypoint 的平衡系数
};

struct TrackerConfig {
    float iou_threshold = 0.3f;
    float conf_threshold = 0.4f;
    int max_age = 30;
    int min_hits = 3;
    int max_tracks = 20;

    // ===== 2D Kalman (legacy) =====
    float q_position = 10.0f;
    float q_velocity = 1.0f;
    float q_acceleration = 0.1f;
    float r_position = 1.0f;
    float p_initial = 10.0f;
    float max_velocity = 1000.0f;

    // ===== 3D Kalman (P0 upgrade, reference: Tongji 11D EKF) =====
    bool use_3d_kalman = true;                       // Use 3D EKF instead of 2D
    float q_3d_position = 0.1f;                      // Position process noise
    float q_3d_velocity = 10.0f;                     // Velocity process noise
    float q_3d_yaw = 0.1f;                           // Yaw process noise
    float q_3d_yaw_velocity = 10.0f;                 // Yaw velocity noise
    float q_3d_radius = 0.01f;                       // Radius noise
    float r_3d_yaw = 0.01f;                          // Yaw measurement noise
    float r_3d_pitch = 0.01f;                        // Pitch measurement noise
    float r_3d_distance = 1.0f;                      // Distance measurement noise
    float r_3d_angle = 0.1f;                         // Armor angle measurement noise
    float p_3d_initial = 1.0f;                       // Initial covariance
    float nis_threshold = 7.815f;                    // Chi-squared 95% (df=4)
    int nis_window_size = 100;                       // NIS sliding window
    float nis_fail_ratio = 0.3f;                     // Reset if >30% fails
    float adapt_scale_factor = 1.0f;                 // Adaptive noise scale

    // ===== Target model =====
    int default_armor_count = 4;                     // 2 or 4 armor plates
    float small_rotation_radius = 0.15f;             // Small vehicle radius (m)
    float large_rotation_radius = 0.25f;             // Large vehicle radius (m)
    float armor_height_diff = 0.13f;                 // Height diff between plates (m)

    // ReID
    bool reid_enabled = true;
    std::string reid_model_path;
    float max_cosine_distance = 0.3f;

    // Smoothing
    bool smoothing_enabled = true;
    float ema_alpha = 0.8f;

    // Prediction
    int prediction_horizon_ms = 50;
    bool enable_aim_prediction = true;
};

struct ControlConfig {
    // Camera intrinsic
    float fx = 886.5f, fy = 886.5f;
    float cx = 320.0f, cy = 240.0f;
    float k1 = 0.0f, k2 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    int image_width = 640;
    int image_height = 480;

    // Camera extrinsic
    float cam_offset_x = 0.0f;
    float cam_offset_y = 0.0f;
    float cam_offset_z = 0.0f;

    // Armor dimensions (meters)
    float small_armor_width = 0.140f;
    float small_armor_height = 0.125f;
    float large_armor_width = 0.230f;
    float large_armor_height = 0.125f;

    // PID parameters
    float pitch_P = 8.0f, pitch_I = 0.0f, pitch_D = 0.5f;
    float yaw_P = 8.0f, yaw_I = 0.0f, yaw_D = 0.5f;
    float max_pitch_out = 3.14f, max_yaw_out = 3.14f;

    // Ballistic
    float init_velocity = 28.0f;
    float gravity = 9.81f;
    bool use_ballistic_compensation = true;

    // Target
    int target_color = 0;  // 0=RED, 1=BLUE
    int lock_threshold = 5;
    int unlock_threshold = 15;
};

}  // namespace rm_aiming
