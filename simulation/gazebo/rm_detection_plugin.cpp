/**
 * @file rm_detection_plugin.cpp
 * @brief Gazebo plugin for RM armor detection ground truth publishing
 *
 * This plugin:
 * 1. Subscribes to enemy robot pose from Gazebo
 * 2. Computes projected armor plate positions in camera image
 * 3. Publishes ground truth detections via ROS2 topics
 * 4. Simulates detection noise (confidence, bbox variations)
 *
 * ROS2 Topics published:
 *   /rm_sim/detections      - ArmorObject[] (our custom message)
 *   /rm_sim/ground_truth    - TransformStamped[] (full 6DOF pose)
 *   /rm_sim/robot_state     - TwistStamped (velocity for EKF prediction)
 */

#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/transport/transport.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/sensors/sensors.hh>

#include <ros/ros.h>
#include <ros/callback_queue.h>
#include <ros/advertise_options.hpp>

#include <geometry_msgs/TransformStamped.h>
#include <geometry_msgs/TwistStamped.h>
#include <nav_msgs/Odometry.h>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <random>
#include <vector>
#include <string>
#include <cmath>

namespace gazebo {

/// Armor plate parameters (RM 2024 standard)
struct ArmorPlateParams {
    // Small armor: 140mm x 125mm (RM official spec)
    static constexpr double SMALL_WIDTH = 0.140;
    static constexpr double SMALL_HEIGHT = 0.125;
    // Large armor: 230mm x 125mm (RM official spec)
    static constexpr double LARGE_WIDTH = 0.230;
    static constexpr double LARGE_HEIGHT = 0.125;
    // Gimbal center height above chassis
    static constexpr double GIMBAL_HEIGHT = 0.18;
};

// Camera intrinsic parameters (simulated MV camera)
struct CameraIntrinsics {
    double fx = 886.5405;  // Default for 640x480
    double fy = 886.5405;
    double cx = 320.0;
    double cy = 240.0;
    int width = 640;
    int height = 480;
    double hfov = 1.8;  // radians (~103 degrees)
};

/**
 * @brief Ground truth detection data structure
 */
struct GroundTruthDetection {
    int armor_id;              // 1-5 (armor plate number)
    int team_color;            // 0=red, 1=blue
    int armor_type;            // 0=small, 1=large
    double confidence;         // Simulated confidence
    double x, y, w, h;        // 2D bbox in image
    double distance;           // Depth in meters
    // 3D corners in camera frame (8 corners of the plate)
    std::vector<Eigen::Vector3d> corners_3d;
    std::vector<cv::Point2d> corners_2d;
};

/**
 * @brief RM Detection Plugin
 *
 * Publishes ground truth detection data that can be used by the vision pipeline.
 * Simulates realistic detection noise including:
 * - Confidence variations
 * - Bbox position noise
 * - Occasional occlusion
 */
class RMDetectionPlugin : public ModelPlugin {
public:
    RMDetectionPlugin() : ModelPlugin() {}
    virtual ~RMDetectionPlugin() {
        if (this->ros_node_) {
            this->ros_node_->shutdown();
        }
    }

    /// Called when plugin is loaded
    void Load(physics::ModelPtr _model, sdf::ElementPtr _sdf) {
        this->model_ = _model;
        this->world_ = physics::get_world(model_->GetWorld()->Name());

        // Parse parameters
        if (_sdf->HasElement("camera")) {
            auto cam = _sdf->GetElement("camera");
            cam_config_.width = cam->Get<int>("width");
            cam_config_.height = cam->Get<int>("height");
            cam_config_.hfov = cam->Get<double>("hfov");
            // Compute focal length from FOV
            cam_config_.fx = cam_config_.width / (2.0 * tan(cam_config_.hfov / 2.0));
            cam_config_.fy = cam_config_.fx;
            cam_config_.cx = cam_config_.width / 2.0;
            cam_config_.cy = cam_config_.height / 2.0;
        }

        if (_sdf->HasElement("detection")) {
            auto det = _sdf->GetElement("detection");
            conf_threshold_ = det->Get<double>("conf_threshold");
            add_noise_ = det->Get<bool>("add_noise");
            noise_std_ = det->Get<double>("noise_std");
            occlusion_prob_ = det->Get<double>("occlusion_probability");
        }

        if (_sdf->HasElement("robot")) {
            auto rob = _sdf->GetElement("robot");
            std::string color = rob->Get<std::string>("color");
            team_color_ = (color == "blue") ? 1 : 0;
            std::string size = rob->Get<std::string>("armor_size");
            armor_size_ = (size == "large") ? 1 : 0;
        }

        // Movement pattern
        if (_sdf->HasElement("movement")) {
            auto mv = _sdf->GetElement("movement");
            move_type_ = mv->Get<std::string>("type");
            center_x_ = mv->Get<double>("center");
            center_y_ = mv->Get<double>("center");
            mv->GetElement("center")->GetElement("y")->GetValue(center_y_);
            radius_ = mv->Get<double>("radius");
            ang_speed_ = mv->Get<double>("angular_speed");
        }

        // Initialize ROS
        if (!ros::isInitialized()) {
            int argc = 0;
            ros::init(argc, nullptr, "rm_detection_plugin",
                      ros::init_options::NoSigintHandler);
        }
        this->ros_node_ = std::make_unique<ros::NodeHandle>("rm_sim");

        // Publishers
        this->det_pub_ = this->ros_node_->advertise<geometry_msgs::TwistStamped>(
            "/rm_sim/detections", 10);
        this->gt_pub_ = this->ros_node_->advertise<geometry_msgs::TransformStamped>(
            "/rm_sim/ground_truth", 10);
        this->vel_pub_ = this->ros_node_->advertise<geometry_msgs::TwistStamped>(
            "/rm_sim/robot_velocity", 10);

        // Listen to world updates
        this->update_conn_ = event::Events::ConnectWorldUpdateBegin(
            std::bind(&RMDetectionPlugin::OnUpdate, this));

        ROS_INFO("[RMDetectionPlugin] Loaded for model: %s", model_->GetName().c_str());
    }

    /// Called at every physics step
    void OnUpdate() {
        common::Time cur_time = this->world_->SimTime();

        // Update at fixed rate (e.g., 30Hz detection)
        if ((cur_time - last_det_time_).Double() < 1.0 / detect_rate_) {
            return;
        }
        last_det_time_ = cur_time;

        // Move enemy robot (simple pattern)
        updateEnemyPosition(cur_time);

        // Get robot pose
        ignition::math::Pose3d robot_pose = model_->WorldPose();
        ignition::math::Vector3d robot_pos = robot_pose.Pos();
        ignition::math::Quaterniond robot_rot = robot_pose.Rot();

        // Simulate our camera position (fixed, at origin, looking toward enemy)
        ignition::math::Pose3d camera_pose(0, 0, 0.5, 0, 0, 0);

        // Compute detections
        std::vector<GroundTruthDetection> detections;
        computeDetections(robot_pose, camera_pose, detections);

        // Publish detections
        publishDetections(detections, robot_pose);
        publishGroundTruth(robot_pose, cur_time);
        publishVelocity(cur_time);
    }

private:
    void updateEnemyPosition(const common::Time& time) {
        // Apply movement pattern
        double t = time.Double();
        double x, y;

        if (move_type_ == "circular") {
            x = center_x_ + radius_ * cos(ang_speed_ * t);
            y = center_y_ + radius_ * sin(ang_speed_ * t);
        } else if (move_type_ == "figure_eight") {
            x = center_x_ + radius_ * sin(ang_speed_ * t);
            y = center_y_ + radius_ * sin(2.0 * ang_speed_ * t) * 0.5;
        } else {
            x = center_x_;
            y = center_y_;
        }

        // Update model position (simple approach)
        model_->SetWorldPose(ignition::math::Pose3d(
            x, y, 0.2, 0, 0, atan2(y - center_y_, x - center_x_)
        ));
    }

    void computeDetections(
        const ignition::math::Pose3d& robot_pose,
        const ignition::math::Pose3d& camera_pose,
        std::vector<GroundTruthDetection>& detections) {

        // Compute transformation from camera to robot
        ignition::math::Pose3d rel_pose = camera_pose.Inverse() * robot_pose;

        // Distance check
        double dist = rel_pose.Pos().Length();
        if (dist > 8.0 || dist < 0.5) {
            // Out of detection range
            return;
        }

        // Project armor plates
        double plate_width = armor_size_ ? ArmorPlateParams::LARGE_WIDTH : ArmorPlateParams::SMALL_WIDTH;
        double plate_height = armor_size_ ? ArmorPlateParams::LARGE_HEIGHT : ArmorPlateParams::SMALL_HEIGHT;

        // For each of 4 armor plates
        for (int i = 0; i < 4; i++) {
            double angle = i * M_PI / 2.0;  // 0, 90, 180, 270 degrees

            // Armor plate center in robot body frame
            double ax = plate_width * 0.6 * cos(angle);
            double ay = plate_width * 0.6 * sin(angle);
            double az = ArmorPlateParams::GIMBAL_HEIGHT;

            // Transform to world frame
            ignition::math::Vector3d plate_pos_world = robot_pose.Rot().RotateVector(
                ignition::math::Vector3d(ax, ay, az)) + robot_pose.Pos();

            // Transform to camera frame
            ignition::math::Vector3d plate_pos_cam =
                camera_pose.Rot().Inverse().RotateVector(
                    plate_pos_world - camera_pose.Pos());

            // Check if plate is in front of camera
            if (plate_pos_cam.Z() <= 0) continue;

            // Project to image
            double u = cam_config_.fx * plate_pos_cam.X() / plate_pos_cam.Z() + cam_config_.cx;
            double v = cam_config_.fy * plate_pos_cam.Y() / plate_pos_cam.Z() + cam_config_.cy;

            // Check image bounds (with margin)
            double margin = 20.0;
            if (u < -margin || u > cam_config_.width + margin ||
                v < -margin || v > cam_config_.height + margin) {
                continue;
            }

            // Compute apparent size
            double apparent_w = cam_config_.fx * plate_width / plate_pos_cam.Z();
            double apparent_h = cam_config_.fy * plate_height / plate_pos_cam.Z();

            // Clamp to image
            u = std::max(0.0, std::min(u, static_cast<double>(cam_config_.width)));
            v = std::max(0.0, std::min(v, static_cast<double>(cam_config_.height)));
            apparent_w = std::min(apparent_w, static_cast<double>(cam_config_.width));
            apparent_h = std::min(apparent_h, static_cast<double>(cam_config_.height));

            // Occlusion check
            if (std::uniform_real_distribution<>(0, 1)(rng_) < occlusion_prob_) {
                continue;
            }

            GroundTruthDetection det;
            det.armor_id = (i % 4) + 1;
            det.team_color = team_color_;
            det.armor_type = armor_size_;
            det.distance = plate_pos_cam.Z();

            // Simulate confidence based on distance and angle
            double conf = computeConfidence(dist, angle);
            if (add_noise_) {
                conf += std::normal_distribution<>(0, noise_std_)(rng_);
                conf = std::max(0.3, std::min(0.99, conf));
            }
            det.confidence = conf;

            // Bbox
            if (add_noise_) {
                u += std::normal_distribution<>(0, 2.0)(rng_);
                v += std::normal_distribution<>(0, 2.0)(rng_);
                apparent_w *= 1.0 + std::normal_distribution<>(0, 0.05)(rng_);
                apparent_h *= 1.0 + std::normal_distribution<>(0, 0.05)(rng_);
            }

            det.x = u - apparent_w * 0.5;
            det.y = v - apparent_h * 0.5;
            det.w = apparent_w;
            det.h = apparent_h;

            detections.push_back(det);
        }
    }

    double computeConfidence(double distance, double angle_to_camera) {
        // Higher confidence when closer
        double dist_factor = 1.0 - distance / 8.0;
        // Higher when facing camera (front plate)
        double angle_factor = std::abs(cos(angle_to_camera));
        // Small armor harder to detect
        double size_factor = armor_size_ ? 1.0 : 0.9;

        return std::min(0.98, 0.6 + 0.3 * dist_factor + 0.1 * angle_factor * size_factor);
    }

    void publishDetections(const std::vector<GroundTruthDetection>& detections,
                          const ignition::math::Pose3d& robot_pose) {
        // Publish as custom message format
        // For simplicity, we use geometry_msgs::TwistStamped as container:
        // twist.linear.x = num_detections
        // twist.linear.y = first detection x
        // twist.linear.z = first detection y
        // twist.angular.x = first detection w
        // twist.angular.y = first detection h
        // twist.angular.z = first detection conf

        geometry_msgs::TwistStamped msg;
        msg.header.stamp = ros::Time::now();
        msg.header.frame_id = "camera_optical_frame";

        if (!detections.empty()) {
            const auto& d = detections[0];
            msg.twist.linear.x = detections.size();
            msg.twist.linear.y = d.x;
            msg.twist.linear.z = d.y;
            msg.twist.angular.x = d.w;
            msg.twist.angular.y = d.h;
            msg.twist.angular.z = d.confidence;
        }

        this->det_pub_.publish(msg);
    }

    void publishGroundTruth(const ignition::math::Pose3d& pose,
                            const common::Time& time) {
        geometry_msgs::TransformStamped tf;
        tf.header.stamp = ros::Time(time.Double());
        tf.header.frame_id = "world";
        tf.child_frame_id = "enemy_robot";
        tf.transform.translation.x = pose.Pos().X();
        tf.transform.translation.y = pose.Pos().Y();
        tf.transform.translation.z = pose.Pos().Z();
        tf.transform.rotation.x = pose.Rot().X();
        tf.transform.rotation.y = pose.Rot().Y();
        tf.transform.rotation.z = pose.Rot().Z();
        tf.transform.rotation.w = pose.Rot().W();

        this->gt_pub_.publish(tf);
    }

    void publishVelocity(const common::Time& time) {
        // Compute velocity from position change
        static ignition::math::Vector3d last_pos;
        static common::Time last_time;

        ignition::math::Pose3d cur_pose = model_->WorldPose();
        double dt = (time - last_time).Double();
        if (dt > 0) {
            ignition::math::Vector3d vel = (cur_pose.Pos() - last_pos) / dt;

            geometry_msgs::TwistStamped msg;
            msg.header.stamp = ros::Time(time.Double());
            msg.twist.linear.x = vel.X();
            msg.twist.linear.y = vel.Y();
            msg.twist.linear.z = vel.Z();
            this->vel_pub_.publish(msg);

            last_pos = cur_pose.Pos();
            last_time = time;
        }
    }

    // Model reference
    physics::ModelPtr model_;
    physics::WorldPtr world_;

    // ROS
    std::unique_ptr<ros::NodeHandle> ros_node_;
    ros::Publisher det_pub_;
    ros::Publisher gt_pub_;
    ros::Publisher vel_pub_;

    // Camera config
    CameraIntrinsics cam_config_;

    // Detection params
    double conf_threshold_ = 0.85;
    bool add_noise_ = true;
    double noise_std_ = 0.02;
    double occlusion_prob_ = 0.1;

    // Robot params
    int team_color_ = 0;  // 0=red, 1=blue
    int armor_size_ = 0;   // 0=small, 1=large

    // Movement
    std::string move_type_ = "circular";
    double center_x_ = 0, center_y_ = 0;
    double radius_ = 0.8;
    double ang_speed_ = 0.5;

    // Timing
    double detect_rate_ = 30.0;  // Hz
    common::Time last_det_time_;

    // RNG
    std::mt19937 rng_{std::random_device{}()};

    // Update connection
    event::ConnectionPtr update_conn_;
};

// Register plugin
GZ_REGISTER_MODEL_PLUGIN(RMDetectionPlugin)

}  // namespace gazebo
