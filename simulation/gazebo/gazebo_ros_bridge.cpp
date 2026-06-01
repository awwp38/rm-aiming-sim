/**
 * @file gazebo_ros_bridge.cpp
 * @brief ROS bridge between Gazebo simulation and vision pipeline
 *
 * ⚠️  NOTE: This file uses ROS1 APIs (ros::init, ros::NodeHandle, etc.)
 * and is NOT currently compiled in this ROS2 Jazzy project.
 * It is kept as a reference and for future migration.
 *
 * For ROS2, this should be rewritten using rclcpp::Node, rclcpp::Publisher,
 * and the ros2_bridge package for ROS1<->ROS2 communication.
 *
 * This file is NOT compiled - see CMakeLists.txt.
 *
 * Subscribes to:
 *   /rm_sim/detections    - Ground truth detections from Gazebo plugin
 *   /rm_sim/ground_truth   - 6DOF robot pose
 *   /rm_sim/robot_velocity - Robot velocity
 *
 * Publishes to:
 *   /rm_sim/pipeline/detections - Formatted for rm_aiming SimDetector::injectDetections()
 *
 * This allows the C++ pipeline to run against simulated data while
 * receiving realistic ground truth for testing.
 */
#include <ros/ros.h>
#include <geometry_msgs/TransformStamped.h>
#include <geometry_msgs/TwistStamped.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CameraInfo.h>

#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

#include <vector>
#include <memory>
#include <atomic>

// ============================================================================
// Ground Truth Detection Message Format (simplified)
// Received: geometry_msgs::TwistStamped
//   twist.linear.x  = num_detections
//   twist.linear.y  = detection_0.x
//   twist.linear.z  = detection_0.y
//   twist.angular.x = detection_0.w
//   twist.angular.y = detection_0.h
//   twist.angular.z = detection_0.confidence
// ============================================================================

namespace rm_bridge {

struct BridgeConfig {
    bool verbose = true;
    bool publish_images = false;
    int image_width = 640;
    int image_height = 480;
    double min_confidence = 0.3;
};

class GazeboROSBridge {
public:
    GazeboROSBridge(ros::NodeHandle& nh, const BridgeConfig& config)
        : nh_(nh), config_(config) {}

    void subscribe() {
        // Ground truth detections
        det_sub_ = nh_.subscribe(
            "/rm_sim/detections", 10,
            &GazeboROSBridge::onDetections, this);

        // Robot pose
        pose_sub_ = nh_.subscribe(
            "/rm_sim/ground_truth", 10,
            &GazeboROSBridge::onPose, this);

        // Robot velocity
        vel_sub_ = nh_.subscribe(
            "/rm_sim/robot_velocity", 10,
            &GazeboROSBridge::onVelocity, this);

        // Camera image (if available)
        image_sub_ = nh_.subscribe(
            "/rm_sim/camera/image_raw", 10,
            &GazeboROSBridge::onImage, this);

        // Camera info
        info_sub_ = nh_.subscribe(
            "/rm_sim/camera/camera_info", 10,
            &GazeboROSBridge::onCameraInfo, this);

        ROS_INFO("[GazeboROSBridge] Subscribed to simulation topics");
    }

    // Accessors for pipeline
    std::vector<cv::Rect2d> getLatestDetections() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return latest_bboxes_;
    }

    std::vector<double> getLatestConfidences() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return latest_confs_;
    }

    bool hasNewDetections() const {
        return new_detections_.load();
    }

    void consumeDetections() {
        new_detections_.store(false);
    }

    Eigen::Vector3d getEnemyPosition() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return enemy_pos_;
    }

    Eigen::Vector3d getEnemyVelocity() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return enemy_vel_;
    }

    cv::Mat getLatestImage() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return latest_image_;
    }

    sensor_msgs::CameraInfo getCameraInfo() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return latest_cam_info_;
    }

private:
    void onDetections(const geometry_msgs::TwistStamped::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);

        int num = static_cast<int>(msg->twist.linear.x);
        if (num == 0) {
            latest_bboxes_.clear();
            latest_confs_.clear();
            new_detections_.store(true);
            return;
        }

        // Parse detections from TwistStamped
        // For multi-detection, we'd need a custom message type
        // Here we handle single detection per message
        latest_bboxes_.clear();
        latest_confs_.clear();

        double x = msg->twist.linear.y;
        double y = msg->twist.linear.z;
        double w = msg->twist.angular.x;
        double h = msg->twist.angular.y;
        double conf = msg->twist.angular.z;

        if (conf >= config_.min_confidence && w > 0 && h > 0) {
            latest_bboxes_.push_back(cv::Rect2d(x, y, w, h));
            latest_confs_.push_back(conf);
        }

        new_detections_.store(true);
    }

    void onPose(const geometry_msgs::TransformStamped::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        enemy_pos_ = Eigen::Vector3d(
            msg->transform.translation.x,
            msg->transform.translation.y,
            msg->transform.translation.z
        );
    }

    void onVelocity(const geometry_msgs::TwistStamped::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        enemy_vel_ = Eigen::Vector3d(
            msg->twist.linear.x,
            msg->twist.linear.y,
            msg->twist.linear.z
        );
    }

    void onImage(const sensor_msgs::Image::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            latest_image_ = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
        } catch (const cv_bridge::Exception& e) {
            ROS_WARN("CV Bridge error: %s", e.what());
        }
    }

    void onCameraInfo(const sensor_msgs::CameraInfo::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_cam_info_ = *msg;
    }

    ros::NodeHandle& nh_;
    BridgeConfig config_;

    ros::Subscriber det_sub_;
    ros::Subscriber pose_sub_;
    ros::Subscriber vel_sub_;
    ros::Subscriber image_sub_;
    ros::Subscriber info_sub_;

    mutable std::mutex mutex_;
    std::vector<cv::Rect2d> latest_bboxes_;
    std::vector<double> latest_confs_;
    Eigen::Vector3d enemy_pos_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d enemy_vel_ = Eigen::Vector3d::Zero();
    cv::Mat latest_image_;
    sensor_msgs::CameraInfo latest_cam_info_;
    std::atomic<bool> new_detections_{false};
};

}  // namespace rm_bridge

/**
 * @brief Main entry point
 *
 * Usage:
 *   rosrun rm_aiming_sim gazebo_ros_bridge
 *
 * This node bridges Gazebo simulation to the vision pipeline.
 * The pipeline can then use the injected detections for testing.
 */
int main(int argc, char** argv) {
    ros::init(argc, argv, "gazebo_ros_bridge");
    ros::NodeHandle nh;

    // Parse parameters
    rm_bridge::BridgeConfig config;
    nh.param("verbose", config.verbose, true);
    nh.param("publish_images", config.publish_images, false);

    auto bridge = std::make_unique<rm_bridge::GazeboROSBridge>(nh, config);
    bridge->subscribe();

    ROS_INFO("[GazeboROSBridge] Started - bridging simulation to vision pipeline");

    // Spin
    ros::AsyncSpinner spinner(2);
    spinner.start();

    // Main loop (could be integrated with pipeline)
    ros::Rate rate(30);
    while (ros::ok()) {
        // Check for new detections
        if (bridge->hasNewDetections()) {
            auto bboxes = bridge->getLatestDetections();
            auto confs = bridge->getLatestConfidences();

            if (config.verbose && !bboxes.empty()) {
                ROS_INFO("Detections: %zu, First conf: %.3f",
                         bboxes.size(), confs.empty() ? 0.0 : confs[0]);
            }

            // Convert to pipeline format and inject
            // In real integration, this would call SimDetector::injectDetections()
            bridge->consumeDetections();
        }

        rate.sleep();
    }

    return 0;
}
