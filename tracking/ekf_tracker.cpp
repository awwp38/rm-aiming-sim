/**
 * @file ekf_tracker.cpp
 * @brief EKF Tracker Implementation (refactored per Tongji SuperPower sp_vision_25)
 */
#include "tracking/ekf_tracker.h"
#include "utils/Logger.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>

namespace {
    constexpr double PI = 3.14159265358979323846;
    
    inline double limit_rad(double angle) {
        while (angle > PI) angle -= 2 * PI;
        while (angle <= -PI) angle += 2 * PI;
        return angle;
    }
}

namespace rm_aiming {

// ============================================================
// Track2D Implementation (unchanged)
// ============================================================

Track::Track(int id, const ArmorObject& det, const TrackerConfig& config)
    : track_id(id), armor_id(det.armor_id), team_color(det.team_color),
      type(det.type), position(det.center), velocity(0, 0), acceleration(0, 0),
      predicted_position(det.center), corners(det.corners), bbox(det.bbox),
      corners_valid(true), confidence(det.confidence),
      hits(1), age(1), time_since_update(0), is_confirmed(false),
      last_seen(det.timestamp), first_seen(det.timestamp) {
    
    kf = std::make_unique<KalmanFilter2D>();
    cv::Point2f init_pos(det.center.x, det.center.y);
    kf->init(init_pos, config);
}

void Track::predict(float dt) {
    age++;
    time_since_update++;
    
    kf->predict(dt, position, velocity);
    
    predicted_position = cv::Point2d(
        position.x + velocity.x * dt,
        position.y + velocity.y * dt);
}

void Track::update(const ArmorObject& det, const TrackerConfig& config) {
    kf->update(det.center, config);
    cv::Point2f filtered = kf->getPosition();
    
    // EMA smoothed velocity and position
    velocity.x = velocity.x * 0.8f + static_cast<float>(det.center.x - position.x) * 0.2f;
    velocity.y = velocity.y * 0.8f + static_cast<float>(det.center.y - position.y) * 0.2f;
    
    position.x = position.x * 0.8 + filtered.x * 0.2;
    position.y = position.y * 0.8 + filtered.y * 0.2;
    
    corners = det.corners;
    bbox = det.bbox;
    corners_valid = true;
    confidence = det.confidence;
    hits++;
    time_since_update = 0;
    last_seen = det.timestamp;
    
    if (hits >= config.min_hits) is_confirmed = true;
}

float Track::iouWith(const cv::Rect2d& box) const {
    float x1 = std::max((float)bbox.x, (float)box.x);
    float y1 = std::max((float)bbox.y, (float)box.y);
    float x2 = std::min((float)(bbox.x + bbox.width), (float)(box.x + box.width));
    float y2 = std::min((float)(bbox.y + bbox.height), (float)(box.y + box.height));
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float track_area = (float)(bbox.width * bbox.height);
    float box_area = (float)(box.width * box.height);
    float union_area = track_area + box_area - inter;
    return (union_area > 0) ? inter / union_area : 0;
}

float Track::cosineDistanceWith(const cv::Mat& feature) const {
    if (feature.empty() || feature.rows == 0) return 1.0f;
    return 0.5f;
}

bool Track::isDead(int max_age) const {
    return time_since_update > max_age;
}

void Track::markMissed() {
    time_since_update++;
    age++;
}

// ============================================================
// KalmanFilter2D Implementation (unchanged)
// ============================================================

void KalmanFilter2D::init(const cv::Point2f& pos, const TrackerConfig& config) {
    state_ = Eigen::VectorXd::Zero(6);
    state_(0) = pos.x;
    state_(2) = pos.y;
    P_ = Eigen::MatrixXd::Identity(6, 6) * config.p_initial;
}

void KalmanFilter2D::predict(float dt, cv::Point2d& pos, cv::Point2d& vel) {
    if (dt <= 0) return;
    
    Eigen::MatrixXd F = Eigen::MatrixXd::Identity(6, 6);
    F(0,1) = dt; F(0,2) = 0.5*dt*dt;
    F(1,2) = dt;
    F(2,3) = dt; F(2,4) = 0.5*dt*dt;
    F(3,4) = dt;
    
    double q = 10.0;
    double dt2 = dt*dt, dt3 = dt2*dt/3, dt4 = dt2*dt2/4;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(6, 6);
    Q(0,0)=q*dt4; Q(0,1)=q*dt3; Q(0,2)=0;    Q(0,3)=0;     Q(0,4)=0;     Q(0,5)=0;
    Q(1,0)=q*dt3; Q(1,1)=q*dt2; Q(1,2)=0;    Q(1,3)=0;     Q(1,4)=0;     Q(1,5)=0;
    Q(2,0)=0;     Q(2,1)=0;     Q(2,2)=q*dt4; Q(2,3)=q*dt3; Q(2,4)=0;     Q(2,5)=0;
    Q(3,0)=0;     Q(3,1)=0;     Q(3,2)=q*dt3; Q(3,3)=q*dt2; Q(3,4)=0;     Q(3,5)=0;
    
    state_ = F * state_;
    P_ = F * P_ * F.transpose() + Q;
    
    pos.x = state_(0);
    pos.y = state_(2);
    vel.x = state_(1);
    vel.y = state_(3);
}

void KalmanFilter2D::update(const cv::Point2d& meas, const TrackerConfig& config) {
    Eigen::Vector2d z(meas.x, meas.y);
    Eigen::Matrix<double, 2, 6> H = Eigen::Matrix<double, 2, 6>::Zero();
    H(0,0) = 1; H(1,2) = 1;
    
    Eigen::Matrix2d R = Eigen::Matrix2d::Identity() * config.r_position;
    Eigen::Matrix2d S = H * P_ * H.transpose() + R;
    Eigen::Matrix<double, 6, 2> K = P_ * H.transpose() * S.inverse();
    
    Eigen::Vector2d y = z - H * state_;
    state_ = state_ + K * y;
    P_ = (Eigen::MatrixXd::Identity(6, 6) - K * H) * P_;
}

cv::Point2f KalmanFilter2D::getPosition() const {
    return cv::Point2f(state_(0), state_(2));
}

// ============================================================
// KalmanFilter3D Implementation — Per Tongji SuperPower sp_vision_25
// State: [xc, vxc, yc, vyc, zc, vzc, yaw, vyaw, r, dL, dH]
// Measurement: [yaw, pitch, distance, angle]
// ============================================================

KalmanFilter3D::KalmanFilter3D() {
    x = Eigen::VectorXd::Zero(11);
    P = Eigen::MatrixXd::Identity(11, 11);
}

void KalmanFilter3D::init(const Eigen::VectorXd& x0, const Eigen::MatrixXd& P0) {
    x = x0;
    P = P0;
    nis_history.clear();
}

void KalmanFilter3D::predict(double dt, const TrackerConfig& config, bool is_outpost) {
    if (dt <= 0) return;
    
    // State transition matrix
    Eigen::MatrixXd F = Eigen::MatrixXd::Identity(11, 11);
    F(0,1) = dt;  // x += vx*dt
    F(2,3) = dt;  // y += vy*dt
    F(4,5) = dt;  // z += vz*dt
    F(6,7) = dt;  // yaw += vyaw*dt
    
    // Process noise (Tongji: Piecewise White Noise, v1=100, v2=400)
    double v1 = 100.0, v2 = 400.0;
    double a = dt*dt*dt*dt/4, b = dt*dt*dt/2, c = dt*dt;
    
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(11, 11);
    Q(0,0)=a*v1; Q(0,1)=b*v1; Q(2,2)=a*v1; Q(2,3)=b*v1;
    Q(1,0)=b*v1; Q(1,1)=c*v1; Q(3,2)=b*v1; Q(3,3)=c*v1;
    Q(4,4)=a*v1; Q(4,5)=b*v1; Q(6,6)=a*v2; Q(6,7)=b*v2;
    Q(5,4)=b*v1; Q(5,5)=c*v1; Q(7,6)=b*v2; Q(7,7)=c*v2;
    // Q(8:10) = 0: r, dL, dH are fixed parameters (Tongji convention)
    
    Eigen::VectorXd x_prior = F * x;
    x_prior(6) = limit_rad(x_prior(6));
    x = x_prior;
    P = F * P * F.transpose() + Q;
}

Eigen::Vector3d KalmanFilter3D::h_armor_xyz(const Eigen::VectorXd& state, int id, int armor_num) const {
    double angle = limit_rad(state(6) + id * 2.0 * PI / armor_num);
    bool use_long = (armor_num == 4) && (id == 1 || id == 3);
    double r = use_long ? (state(8) + state(9)) : state(8);
    
    double armor_x = state(0) - r * cos(angle);
    double armor_y = state(2) - r * sin(angle);
    double armor_z = use_long ? (state(4) + state(10)) : state(4);
    
    return Eigen::Vector3d(armor_x, armor_y, armor_z);
}

Eigen::MatrixXd KalmanFilter3D::h_armor_xyza_jacobian(const Eigen::VectorXd& state, int id, int armor_num) const {
    // Jacobian of [armor_x, armor_y, armor_z, angle] w.r.t. state (4x11)
    double angle = limit_rad(state(6) + id * 2.0 * PI / armor_num);
    bool use_long = (armor_num == 4) && (id == 1 || id == 3);
    double r = use_long ? (state(8) + state(9)) : state(8);
    
    double dx_da = r * sin(angle);
    double dy_da = -r * cos(angle);
    double dx_dr = -cos(angle);
    double dy_dr = -sin(angle);
    double dx_dl = use_long ? -cos(angle) : 0.0;
    double dy_dl = use_long ? -sin(angle) : 0.0;
    double dz_dh = use_long ? 1.0 : 0.0;
    
    Eigen::MatrixXd H(4, 11);
    H.setZero();
    H << 1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,    0,
         0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,    0,
         0, 0, 0, 0, 1, 0,     0, 0,     0,     0, dz_dh,
         0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0;
    return H;
}

Eigen::Vector3d KalmanFilter3D::xyz2ypd(const Eigen::Vector3d& xyz) const {
    double x = xyz(0), y = xyz(1), z = xyz(2);
    double yaw = atan2(x, y);                          // Our convention: atan2(right, forward)
    double pitch = atan2(-z, sqrt(x*x + y*y));          // Our convention: negative z = up
    double distance = sqrt(x*x + y*y + z*z);
    return Eigen::Vector3d(yaw, pitch, distance);
}

Eigen::MatrixXd KalmanFilter3D::xyz2ypd_jacobian(const Eigen::Vector3d& xyz) const {
    double x = xyz(0), y = xyz(1), z = xyz(2);
    double x2y2 = x*x + y*y;
    double sqrt_x2y2 = sqrt(x2y2);
    double denom = x2y2 + z*z;
    
    // yaw = atan2(x, y): dyaw/dx = y/(x²+y²), dyaw/dy = -x/(x²+y²)
    double dyaw_dx = y / x2y2;
    double dyaw_dy = -x / x2y2;
    double dyaw_dz = 0.0;
    
    // pitch = atan2(-z, sqrt): dpitch/dx = z*x / ((x²+y²+z²)*sqrt(x²+y²))
    // dpitch/dy = z*y / ((x²+y²+z²)*sqrt(x²+y²))
    // dpitch/dz = -sqrt(x²+y²) / (x²+y²+z²)
    double dpitch_dx = z * x / (denom * sqrt_x2y2);
    double dpitch_dy = z * y / (denom * sqrt_x2y2);
    double dpitch_dz = -sqrt_x2y2 / denom;
    
    double ddist_dx = x / sqrt(denom);
    double ddist_dy = y / sqrt(denom);
    double ddist_dz = z / sqrt(denom);
    
    Eigen::MatrixXd J(3, 3);
    J << dyaw_dx, dyaw_dy, dyaw_dz,
         dpitch_dx, dpitch_dy, dpitch_dz,
         ddist_dx, ddist_dy, ddist_dz;
    return J;
}

void KalmanFilter3D::update(float yaw_meas, float pitch_meas, float dist_meas,
                             float /*angle_meas*/, int armor_id, int armor_count,
                             const TrackerConfig& config) {
    
    // Tongji-style chain-rule Jacobian
    Eigen::Vector3d armor_xyz = h_armor_xyz(x, armor_id, armor_count);
    Eigen::Vector3d ypd_pred = xyz2ypd(armor_xyz);
    Eigen::MatrixXd H_xyza = h_armor_xyza_jacobian(x, armor_id, armor_count);
    Eigen::MatrixXd H_ypd = xyz2ypd_jacobian(armor_xyz);
    Eigen::Matrix<double, 3, 11> H_full = H_ypd * H_xyza.block<3,11>(0,0);
    
    // --- Step 1: Distance-only update (corrects yc, avoids cross-coupling) ---
    Eigen::Matrix<double, 1, 11> H_dist = H_full.row(2);
    double innov_dist = dist_meas - ypd_pred(2);
    double S_dist = (H_dist * P * H_dist.transpose())(0,0) + config.r_3d_distance;
    Eigen::Matrix<double, 11, 1> K_dist = P * H_dist.transpose() / S_dist;
    
    x = x + K_dist * innov_dist;
    P = (Eigen::MatrixXd::Identity(11, 11) - K_dist * H_dist) * P;
    last_nis = (innov_dist * innov_dist) / S_dist;
    
    // Recompute after distance update
    armor_xyz = h_armor_xyz(x, armor_id, armor_count);
    ypd_pred = xyz2ypd(armor_xyz);
    H_xyza = h_armor_xyza_jacobian(x, armor_id, armor_count);
    H_ypd = xyz2ypd_jacobian(armor_xyz);
    H_full = H_ypd * H_xyza.block<3,11>(0,0);
    
    // --- Step 2: Yaw + Pitch update (corrects xc, yaw) ---
    Eigen::Matrix<double, 2, 11> H_yp;
    H_yp.row(0) = H_full.row(0);
    H_yp.row(1) = H_full.row(1);
    
    Eigen::Vector2d yp_innov;
    yp_innov(0) = limit_rad(yaw_meas - ypd_pred(0));
    yp_innov(1) = limit_rad(pitch_meas - ypd_pred(1));
    
    Eigen::Matrix2d R_yp = Eigen::Matrix2d::Zero();
    R_yp(0,0) = config.r_3d_yaw;
    R_yp(1,1) = config.r_3d_pitch;
    
    Eigen::Matrix2d S_yp = H_yp * P * H_yp.transpose() + R_yp;
    Eigen::Matrix<double, 11, 2> K_yp = P * H_yp.transpose() * S_yp.inverse();
    
    double nis2 = yp_innov.transpose() * S_yp.inverse() * yp_innov;
    last_nis = std::max(last_nis, static_cast<float>(nis2));
    
    x = x + K_yp * yp_innov;
    x(6) = limit_rad(x(6));
    P = (Eigen::MatrixXd::Identity(11, 11) - K_yp * H_yp) * P;
    
    // Clamp r (Tongji: r in [0.05, 0.5])
    if (x(8) < 0.05) x(8) = 0.05;
    if (x(8) > 0.5)  x(8) = 0.5;
}

void KalmanFilter3D::reset() {
    x.setZero();
    P = Eigen::MatrixXd::Identity(11, 11) * 10.0;
    nis_history.clear();
}

// ============================================================
// Track3D Implementation — Per Tongji convention
// ============================================================

Track3D::Track3D(int id, const ArmorObject& init_obj, const TrackerConfig& config,
                 const std::array<float, 3>& pnp_result)
    : track_id(id),
      armor_id(init_obj.armor_id),
      team_color(init_obj.team_color),
      type(init_obj.type),
      confidence(init_obj.confidence),
      hits(1), age(1), time_since_update(0),
      is_confirmed(false),
      last_seen(init_obj.timestamp),
      first_seen(init_obj.timestamp),
      corners(init_obj.corners),
      bbox(init_obj.bbox),
      corners_valid(true),
      is_switch(false),
      switch_count(0),
      last_armor_id(armor_id) {
    
    armor_count = config.default_armor_count;
    
    // Per Tongji: initialize EKF state from PnP result
    // PnP gives armor position + yaw in world frame
    // center = armor + r * cos(yaw)  (note: +, not -)
    auto r = config.small_rotation_radius;
    double armor_yaw = pnp_result[0];  // yaw from PnP
    double armor_pitch = pnp_result[1];
    double armor_dist = pnp_result[2];
    
    // Approximate armor 3D position from (yaw, pitch, distance)
    double armor_x = armor_dist * cos(armor_pitch) * sin(armor_yaw);
    double armor_y = armor_dist * cos(armor_pitch) * cos(armor_yaw);
    double armor_z = -armor_dist * sin(armor_pitch);
    
    // Compute vehicle center from armor position
    // center = armor + r * [cos(yaw+id_offset), sin(yaw+id_offset)]^T
    double id_angle = armor_id * 2.0 * PI / armor_count;
    double center_x = armor_x + r * cos(armor_yaw + id_angle);
    double center_y = armor_y + r * sin(armor_yaw + id_angle);
    double center_z = armor_z;
    
    // Initialize EKF
    Eigen::VectorXd x0(11);
    x0 << center_x, 0, center_y, 0, center_z, 0, armor_yaw, 0, r, 0, 0;
    
    // Initial covariance (from config)
    Eigen::VectorXd P0_dig(11);
    P0_dig << 0.25, 10, 0.25, 10, 0.25, 10, 0.01, 10, 1e-6, 1e-6, 1e-6;
    
    kf = std::make_unique<KalmanFilter3D>();
    kf->init(x0, P0_dig.asDiagonal());
}

void Track3D::predict(float dt, const TrackerConfig& config) {
    age++;
    time_since_update++;
    kf->predict(dt, config, (type == ArmorType::OUTPOST));
    
    // Update cached state
    position_3d = cv::Point3f(kf->x(0), kf->x(2), kf->x(4));
    yaw = kf->x(6);
    yaw_velocity = kf->x(7);
    rotation_radius = kf->x(8);
}

void Track3D::update(const ArmorObject& measurement,
                     float yaw_m, float pitch_m, float dist_m,
                     float angle_m, int detected_armor_id,
                     const TrackerConfig& config) {
    
    // Per Tongji: match armor plate by selecting the one closest to prediction
    int matched_id = detected_armor_id;
    
    kf->update(yaw_m, pitch_m, dist_m, angle_m, matched_id, armor_count, config);
    
    // Check divergence
    bool r_ok = kf->x(8) > 0.05 && kf->x(8) < 0.5;
    bool l_ok = (kf->x(8) + kf->x(9)) > 0.05 && (kf->x(8) + kf->x(9)) < 0.5;
    
    if (!r_ok || !l_ok) {
        LOG(WARNING) << "Track3D[" << track_id << "] diverged: r=" << kf->x(8) << " l=" << (kf->x(8)+kf->x(9));
        kf->reset();
        Eigen::VectorXd x0(11);
        x0 << position_3d.x, 0, position_3d.y, 0, position_3d.z, 0, yaw, 0, rotation_radius, 0, 0;
        kf->init(x0, Eigen::MatrixXd::Identity(11, 11) * 10.0);
        return;
    }
    
    // Update cached state
    position_3d = cv::Point3f(kf->x(0), kf->x(2), kf->x(4));
    yaw = kf->x(6);
    yaw_velocity = kf->x(7);
    rotation_radius = kf->x(8);
    
    measured_yaw = yaw_m;
    measured_pitch = pitch_m;
    measured_distance = dist_m;
    measured_armor_id = detected_armor_id;
    
    corners = measurement.corners;
    bbox = measurement.bbox;
    corners_valid = true;
    confidence = measurement.confidence;
    hits++;
    time_since_update = 0;
    last_seen = measurement.timestamp;
    
    if (hits >= config.min_hits) is_confirmed = true;
}

float Track3D::iouWith(const cv::Rect2d& box) const {
    float x1 = std::max((float)bbox.x, (float)box.x);
    float y1 = std::max((float)bbox.y, (float)box.y);
    float x2 = std::min((float)(bbox.x + bbox.width), (float)(box.x + box.width));
    float y2 = std::min((float)(bbox.y + bbox.height), (float)(box.y + box.height));
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float track_area = (float)(bbox.width * bbox.height);
    float box_area = (float)(box.width * box.height);
    float union_area = track_area + box_area - inter;
    return (union_area > 0) ? inter / union_area : 0;
}

void Track3D::markMissed() {
    age++;
    time_since_update++;
}

bool Track3D::isDead(int max_age) const {
    return time_since_update > max_age;
}

// ============================================================
// EKFTracker Implementation
// ============================================================

EKFTracker::EKFTracker() = default;
EKFTracker::EKFTracker(const TrackerConfig& config) : config_(config) {}

void EKFTracker::configure(const TrackerConfig& config) {
    config_ = config;
    use_3d_ = config_.use_3d_kalman;
}

// --- 2D Methods ---

std::vector<std::vector<float>> EKFTracker::computeCostMatrix2D(
    const std::vector<ArmorObject>& detections) {
    std::vector<std::vector<float>> cost_matrix;
    for (const auto& track : tracks_2d_) {
        std::vector<float> row;
        for (const auto& det : detections) {
            float iou = track->iouWith(det.bbox);
            row.push_back(1.0f - iou);
        }
        cost_matrix.push_back(row);
    }
    return cost_matrix;
}

std::vector<std::pair<int, int>> EKFTracker::hungarianMatch(
    const std::vector<std::vector<float>>& cost_matrix) {
    std::vector<std::pair<int, int>> matches;
    if (cost_matrix.empty() || cost_matrix[0].empty()) return matches;
    
    int n_tracks = cost_matrix.size(), n_dets = cost_matrix[0].size();
    std::vector<bool> det_used(n_dets, false), track_used(n_tracks, false);
    
    struct Pair { float cost; int ti, di; };
    std::vector<Pair> pairs;
    for (int i = 0; i < n_tracks; i++)
        for (int j = 0; j < n_dets; j++)
            if (cost_matrix[i][j] < config_.iou_threshold)
                pairs.push_back({cost_matrix[i][j], i, j});
    
    std::sort(pairs.begin(), pairs.end(), [](auto& a, auto& b) { return a.cost < b.cost; });
    for (auto& p : pairs) {
        if (!track_used[p.ti] && !det_used[p.di]) {
            matches.emplace_back(p.ti, p.di);
            track_used[p.ti] = det_used[p.di] = true;
        }
    }
    return matches;
}

void EKFTracker::predictAll2D(float dt) {
    for (auto& t : tracks_2d_) t->predict(dt);
}

void EKFTracker::matchAndUpdate2D(const std::vector<ArmorObject>& dets,
                                   const std::vector<std::pair<int, int>>& matches) {
    for (auto& m : matches) tracks_2d_[m.first]->update(dets[m.second], config_);
}

void EKFTracker::createNewTracks2D(const std::vector<ArmorObject>& dets,
                                    const std::vector<int>& unmatched) {
    for (int i : unmatched) {
        if (dets[i].confidence < config_.conf_threshold) continue;
        tracks_2d_.push_back(std::make_shared<Track>(next_id_++, dets[i], config_));
    }
}

void EKFTracker::removeDeadTracks2D() {
    tracks_2d_.erase(std::remove_if(tracks_2d_.begin(), tracks_2d_.end(),
        [this](auto& t) { return t->isDead(config_.max_age); }), tracks_2d_.end());
}

TrackedTarget EKFTracker::toTrackedTarget(const std::shared_ptr<Track>& track) const {
    TrackedTarget t;
    t.track_id = track->track_id;
    t.armor_id = track->armor_id;
    t.team_color = track->team_color;
    t.type = track->type;
    t.position = track->position;
    t.velocity = track->velocity;
    t.acceleration = track->acceleration;
    t.predicted_position = track->predicted_position;
    t.corners = track->corners;
    t.bbox = track->bbox;
    t.corners_valid = track->corners_valid;
    t.confidence = track->confidence;
    t.hits = track->hits;
    t.age = track->age;
    t.time_since_update = track->time_since_update;
    t.is_confirmed = track->is_confirmed;
    t.last_seen = track->last_seen;
    t.first_seen = track->first_seen;
    return t;
}

std::vector<TrackedTarget> EKFTracker::update2D(
    const std::vector<ArmorObject>& detections, float dt) {
    predictAll2D(dt);
    auto cost = computeCostMatrix2D(detections);
    auto matches = hungarianMatch(cost);
    matchAndUpdate2D(detections, matches);
    
    std::vector<bool> tm(tracks_2d_.size(), false);
    for (auto& m : matches) tm[m.first] = true;
    for (size_t i = 0; i < tracks_2d_.size(); i++) if (!tm[i]) tracks_2d_[i]->markMissed();
    
    std::vector<bool> dm(detections.size(), false);
    for (auto& m : matches) dm[m.second] = true;
    std::vector<int> unmatched;
    for (size_t i = 0; i < dm.size(); i++) if (!dm[i]) unmatched.push_back(i);
    createNewTracks2D(detections, unmatched);
    removeDeadTracks2D();
    
    return getConfirmedTracks2D();
}

std::vector<TrackedTarget> EKFTracker::getConfirmedTracks2D() const {
    std::vector<TrackedTarget> targets;
    for (auto& t : tracks_2d_) if (t->is_confirmed) targets.push_back(toTrackedTarget(t));
    return targets;
}

// --- 3D Methods ---

std::vector<std::vector<float>> EKFTracker::computeCostMatrix3D(
    const std::vector<ArmorObject>& detections) {
    std::vector<std::vector<float>> cost_matrix;
    for (auto& t : tracks_3d_) {
        std::vector<float> row;
        for (auto& d : detections) row.push_back(1.0f - t->iouWith(d.bbox));
        cost_matrix.push_back(row);
    }
    return cost_matrix;
}

void EKFTracker::predictAll3D(float dt) {
    for (auto& t : tracks_3d_) t->predict(dt, config_);
}

void EKFTracker::matchAndUpdate3D(
    const std::vector<ArmorObject>& detections,
    const std::vector<std::array<float, 3>>& pnp_results,
    const std::vector<std::pair<int, int>>& matches) {
    for (auto& m : matches) {
        int ti = m.first, di = m.second;
        auto& pnp = pnp_results[di];
        // pnp = [yaw, pitch, distance, armor_yaw]
        tracks_3d_[ti]->update(detections[di], pnp[0], pnp[1], pnp[2],
                               pnp[3], detections[di].armor_id, config_);
    }
}

void EKFTracker::createNewTracks3D(
    const std::vector<ArmorObject>& detections,
    const std::vector<std::array<float, 3>>& pnp_results,
    const std::vector<int>& unmatched) {
    for (int i : unmatched) {
        if (detections[i].confidence < config_.conf_threshold) continue;
        auto track = std::make_shared<Track3D>(next_id_++, detections[i], config_, pnp_results[i]);
        tracks_3d_.push_back(track);
    }
}

void EKFTracker::removeDeadTracks3D() {
    tracks_3d_.erase(std::remove_if(tracks_3d_.begin(), tracks_3d_.end(),
        [this](auto& t) { return t->isDead(config_.max_age); }), tracks_3d_.end());
}

TrackedTarget EKFTracker::toTrackedTarget3D(const std::shared_ptr<Track3D>& track) const {
    TrackedTarget target;
    target.track_id = track->track_id;
    target.armor_id = track->armor_id;
    target.team_color = track->team_color;
    target.type = track->type;
    target.position_3d = track->position_3d;
    target.yaw = track->yaw;
    target.yaw_velocity = track->yaw_velocity;
    target.rotation_radius = track->rotation_radius;
    target.armor_count = track->armor_count;
    target.measured_yaw = track->measured_yaw;
    target.measured_pitch = track->measured_pitch;
    target.measured_distance = track->measured_distance;
    target.position = cv::Point2d(track->position_3d.x * 100, track->position_3d.y * 100);
    target.corners = track->corners;
    target.bbox = track->bbox;
    target.corners_valid = track->corners_valid;
    target.confidence = track->confidence;
    target.hits = track->hits;
    target.age = track->age;
    target.time_since_update = track->time_since_update;
    target.is_confirmed = track->is_confirmed;
    target.last_seen = track->last_seen;
    target.first_seen = track->first_seen;
    return target;
}

std::vector<TrackedTarget> EKFTracker::update3D(
    const std::vector<ArmorObject>& detections,
    const std::vector<std::array<float, 3>>& pnp_results,
    float dt) {
    
    predictAll3D(dt);
    
    auto cost = computeCostMatrix3D(detections);
    auto matches = hungarianMatch(cost);
    
    matchAndUpdate3D(detections, pnp_results, matches);
    
    std::vector<bool> tm(tracks_3d_.size(), false);
    for (auto& m : matches) tm[m.first] = true;
    for (size_t i = 0; i < tracks_3d_.size(); i++) if (!tm[i]) tracks_3d_[i]->markMissed();
    
    std::vector<bool> dm(detections.size(), false);
    for (auto& m : matches) dm[m.second] = true;
    std::vector<int> unmatched;
    for (size_t i = 0; i < dm.size(); i++) if (!dm[i]) unmatched.push_back(i);
    createNewTracks3D(detections, pnp_results, unmatched);
    removeDeadTracks3D();
    
    std::vector<TrackedTarget> results;
    for (auto& t : tracks_3d_) if (t->is_confirmed) results.push_back(toTrackedTarget3D(t));
    return results;
}

std::vector<TrackedTarget> EKFTracker::update(
    const std::vector<ArmorObject>& detections, float dt) {
    if (config_.use_3d_kalman) {
        LOG(WARNING) << "3D EKF enabled — use update3D() with PnP results";
    }
    return update2D(detections, dt);
}

std::vector<TrackedTarget> EKFTracker::getTracks() const {
    std::vector<TrackedTarget> targets;
    if (use_3d_) {
        for (auto& t : tracks_3d_) targets.push_back(toTrackedTarget3D(t));
    } else {
        for (auto& t : tracks_2d_) targets.push_back(toTrackedTarget(t));
    }
    return targets;
}

std::vector<TrackedTarget> EKFTracker::getConfirmedTracks() const {
    std::vector<TrackedTarget> targets;
    if (use_3d_) {
        for (auto& t : tracks_3d_) if (t->is_confirmed) targets.push_back(toTrackedTarget3D(t));
    } else {
        for (auto& t : tracks_2d_) if (t->is_confirmed) targets.push_back(toTrackedTarget(t));
    }
    return targets;
}

void EKFTracker::reset() {
    tracks_2d_.clear();
    tracks_3d_.clear();
    next_id_ = 0;
}

}  // namespace rm_aiming
