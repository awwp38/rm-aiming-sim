/**
 * @file ekf_tracker.h
 * @brief EKF Tracker — Per Tongji SuperPower sp_vision_25 architecture
 */
#pragma once

#include "utils/types.h"
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <deque>
#include <memory>
#include <vector>

namespace rm_aiming {

class KalmanFilter2D {
public:
    void init(const cv::Point2f& pos, const TrackerConfig& config);
    void predict(float dt, cv::Point2d& pos, cv::Point2d& vel);
    void update(const cv::Point2d& meas, const TrackerConfig& config);
    cv::Point2f getPosition() const;

private:
    Eigen::VectorXd state_;   // [x, vx, ax, y, vy, ay]
    Eigen::MatrixXd P_;
};

class KalmanFilter3D {
public:
    Eigen::VectorXd x;        // [xc, vxc, yc, vyc, zc, vzc, yaw, vyaw, r, dL, dH]
    Eigen::MatrixXd P;
    std::deque<float> nis_history;
    float last_nis = 0;

    KalmanFilter3D();
    void init(const Eigen::VectorXd& x0, const Eigen::MatrixXd& P0);
    void predict(double dt, const TrackerConfig& config, bool is_outpost = false);
    void update(const Eigen::Vector4d& z_meas, int armor_id, int armor_num, const TrackerConfig& config);
    void update(float yaw_m, float pitch_m, float dist_m, float angle_m, int armor_id, int armor_count, const TrackerConfig& config);
    void reset();

private:
    Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd& state, int id, int armor_num) const;
    Eigen::MatrixXd h_armor_xyza_jacobian(const Eigen::VectorXd& state, int id, int armor_num) const;
    Eigen::Vector3d xyz2ypd(const Eigen::Vector3d& xyz) const;
    Eigen::MatrixXd xyz2ypd_jacobian(const Eigen::Vector3d& xyz) const;
};

struct Track {
    int track_id, armor_id, team_color;
    ArmorType type;
    cv::Point2d position, velocity, acceleration, predicted_position;
    ArmorCorners corners;
    cv::Rect2d bbox;
    bool corners_valid;
    float confidence;
    int hits, age, time_since_update;
    bool is_confirmed;
    uint64_t last_seen, first_seen;
    std::unique_ptr<KalmanFilter2D> kf;

    Track(int id, const ArmorObject& det, const TrackerConfig& config);
    void predict(float dt);
    void update(const ArmorObject& det, const TrackerConfig& config);
    float iouWith(const cv::Rect2d& box) const;
    float cosineDistanceWith(const cv::Mat& feature) const;
    bool isDead(int max_age) const;
    void markMissed();
};

class Track3D {
public:
    int track_id, armor_id, team_color;
    ArmorType type;
    int armor_count = 4;

    std::unique_ptr<KalmanFilter3D> kf;
    cv::Point3f position_3d;
    float yaw, yaw_velocity, rotation_radius;
    float measured_yaw, measured_pitch, measured_distance;
    int measured_armor_id;
    ArmorCorners corners;
    cv::Rect2d bbox;
    bool corners_valid;
    float confidence;
    int hits, age, time_since_update;
    bool is_confirmed;
    uint64_t last_seen, first_seen;
    bool is_switch;
    int switch_count, last_armor_id;

    Track3D(int id, const ArmorObject& init_obj, const TrackerConfig& config,
            const std::array<float, 3>& pnp_result);
    void predict(float dt, const TrackerConfig& config);
    void update(const ArmorObject& measurement, float yaw_m, float pitch_m, float dist_m,
                float angle_m, int armor_id, const TrackerConfig& config);
    void markMissed();
    float iouWith(const cv::Rect2d& box) const;
    bool isDead(int max_age) const;
};

class EKFTracker {
public:
    EKFTracker();
    explicit EKFTracker(const TrackerConfig& config);
    void configure(const TrackerConfig& config);

    std::vector<TrackedTarget> update2D(const std::vector<ArmorObject>& detections, float dt = 1.0f/60.0f);
    std::vector<TrackedTarget> update3D(const std::vector<ArmorObject>& detections,
                                         const std::vector<std::array<float, 3>>& pnp_results,
                                         float dt = 1.0f/60.0f);
    std::vector<TrackedTarget> update(const std::vector<ArmorObject>& detections, float dt = 1.0f/60.0f);
    std::vector<TrackedTarget> getTracks() const;
    std::vector<TrackedTarget> getConfirmedTracks() const;
    void reset();

private:
    TrackerConfig config_;
    std::vector<std::shared_ptr<Track>> tracks_2d_;
    std::vector<std::shared_ptr<Track3D>> tracks_3d_;
    int next_id_ = 0;
    bool use_3d_ = true;

    // 2D helpers
    std::vector<std::vector<float>> computeCostMatrix2D(const std::vector<ArmorObject>& detections);
    std::vector<std::pair<int, int>> hungarianMatch(const std::vector<std::vector<float>>& cost_matrix);
    void predictAll2D(float dt);
    void matchAndUpdate2D(const std::vector<ArmorObject>& detections, const std::vector<std::pair<int, int>>& matches);
    void createNewTracks2D(const std::vector<ArmorObject>& detections, const std::vector<int>& unmatched);
    void removeDeadTracks2D();
    TrackedTarget toTrackedTarget(const std::shared_ptr<Track>& track) const;
    std::vector<TrackedTarget> getConfirmedTracks2D() const;

    // 3D helpers
    std::vector<std::vector<float>> computeCostMatrix3D(const std::vector<ArmorObject>& detections);
    void predictAll3D(float dt);
    void matchAndUpdate3D(const std::vector<ArmorObject>& detections, const std::vector<std::array<float, 3>>& pnp_results, const std::vector<std::pair<int, int>>& matches);
    void createNewTracks3D(const std::vector<ArmorObject>& detections, const std::vector<std::array<float, 3>>& pnp_results, const std::vector<int>& unmatched);
    void removeDeadTracks3D();
    TrackedTarget toTrackedTarget3D(const std::shared_ptr<Track3D>& track) const;
};

}  // namespace rm_aiming
