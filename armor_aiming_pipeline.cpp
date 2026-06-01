/**
 * @file armor_aiming_pipeline.cpp
 * @brief Complete pipeline implementation
 */
#include "armor_aiming_pipeline.h"
#include "detection/sim_detector.h"
#include "utils/yaml_stub.h"
#include <fstream>
#include <iostream>

namespace rm_aiming {

ArmorAimingPipeline::ArmorAimingPipeline() {
    // Default configs
    detector_config_ = DetectorConfig();
    tracker_config_ = TrackerConfig();
    control_config_ = ControlConfig();
}

ArmorAimingPipeline::~ArmorAimingPipeline() = default;

bool ArmorAimingPipeline::loadConfigs(const std::string& config_dir) {
    try {
        // Load detector config
        YAML::Node det_node = YAML::LoadFile(config_dir + "/detector.yaml");
        if (det_node["detector"]) {
            auto& det = det_node["detector"];
            detector_config_.model_path = det["model_path"].as<std::string>("");
            detector_config_.onnx_path = det["onnx_path"].as<std::string>("");
            detector_config_.model_type = det["model_type"].as<std::string>("yolov8s-pose");
            detector_config_.conf_thres = det["conf_thres"].as<float>(0.5f);
            detector_config_.iou_thres = det["iou_thres"].as<float>(0.4f);
            detector_config_.input_size = det["input_size"].as<int>(640);
            detector_config_.device = det["device"].as<std::string>("cuda:0");
            detector_config_.fp16 = det["fp16"].as<bool>(true);
            detector_config_.int8 = det["int8"].as<bool>(false);

            // Detection mode: "bbox" (legacy) or "keypoint" (SOTA)
            // KEYPOINT mode outputs 4 armor corners directly — no bbox→corner estimation
            std::string det_mode = det["detection_mode"].as<std::string>("keypoint");
            if (det_mode == "bbox") {
                detector_config_.detection_mode = DetectionModelType::BBOX;
                LOG(INFO) << "Detection mode: BBOX (legacy - corners estimated from bbox center)";
            } else {
                detector_config_.detection_mode = DetectionModelType::KEYPOINT;
                LOG(INFO) << "Detection mode: KEYPOINT (SOTA - corners from model output)";
            }

            // KEYPOINT mode specific parameters
            detector_config_.kp_conf_thres = det["kp_conf_thres"].as<float>(0.3f);
            detector_config_.kp_oks_nms = det["kp_oks_nms"].as<bool>(true);
            detector_config_.oks_giou_lambda = det["oks_giou_lambda"].as<float>(0.5f);
            LOG(INFO) << "  OKS-NMS: " << (detector_config_.kp_oks_nms ? "enabled" : "disabled")
                      << ", lambda=" << detector_config_.oks_giou_lambda
                      << ", kp_conf=" << detector_config_.kp_conf_thres;
        }

        // Load tracker config
        YAML::Node track_node = YAML::LoadFile(config_dir + "/tracker.yaml");
        if (track_node["tracker"]) {
            auto& t = track_node["tracker"];
            tracker_config_.iou_threshold = t["iou_threshold"].as<float>(0.3f);
            tracker_config_.conf_threshold = t["conf_threshold"].as<float>(0.4f);
            tracker_config_.max_age = t["max_age"].as<int>(30);
            tracker_config_.min_hits = t["min_hits"].as<int>(3);
            if (t["kalman"]) {
                auto& k = t["kalman"];
                tracker_config_.q_position = k["q_position"].as<float>(10.0f);
                tracker_config_.q_velocity = k["q_velocity"].as<float>(1.0f);
                tracker_config_.q_acceleration = k["q_acceleration"].as<float>(0.1f);
                tracker_config_.r_position = k["r_position"].as<float>(1.0f);
            }
            // 3D EKF params (P0)
            tracker_config_.use_3d_kalman = t["use_3d_kalman"].as<bool>(true);
            if (t["kalman_3d"]) {
                auto& k3 = t["kalman_3d"];
                tracker_config_.q_3d_position = k3["q_position"].as<float>(0.1f);
                tracker_config_.q_3d_velocity = k3["q_velocity"].as<float>(10.0f);
                tracker_config_.q_3d_yaw = k3["q_yaw"].as<float>(0.1f);
                tracker_config_.q_3d_yaw_velocity = k3["q_yaw_velocity"].as<float>(10.0f);
                tracker_config_.q_3d_radius = k3["q_radius"].as<float>(0.01f);
                tracker_config_.r_3d_yaw = k3["r_yaw"].as<float>(0.01f);
                tracker_config_.r_3d_pitch = k3["r_pitch"].as<float>(0.01f);
                tracker_config_.r_3d_distance = k3["r_distance"].as<float>(1.0f);
                tracker_config_.r_3d_angle = k3["r_angle"].as<float>(0.1f);
                tracker_config_.nis_threshold = k3["nis_threshold"].as<float>(7.815f);
                tracker_config_.adapt_scale_factor = k3["adapt_scale"].as<float>(1.0f);
            }
            if (t["target"]) {
                auto& tg = t["target"];
                tracker_config_.default_armor_count = tg["default_armor_count"].as<int>(4);
                tracker_config_.small_rotation_radius = tg["small_radius"].as<float>(0.15f);
                tracker_config_.large_rotation_radius = tg["large_radius"].as<float>(0.25f);
                tracker_config_.armor_height_diff = tg["armor_height_diff"].as<float>(0.13f);
            }
            LOG(INFO) << "Tracker: 3D EKF=" << (tracker_config_.use_3d_kalman ? "ON" : "OFF")
                      << ", armor_count=" << tracker_config_.default_armor_count;
        }

        // Load control config
        YAML::Node ctrl_node = YAML::LoadFile(config_dir + "/control.yaml");
        if (ctrl_node["control"]) {
            auto& c = ctrl_node["control"];
            if (c["camera"]) {
                auto& cam = c["camera"];
                control_config_.fx = cam["fx"].as<float>(886.5f);
                control_config_.fy = cam["fy"].as<float>(886.5f);
                control_config_.cx = cam["cx"].as<float>(320.0f);
                control_config_.cy = cam["cy"].as<float>(240.0f);
                control_config_.k1 = cam["k1"].as<float>(0.0f);
                control_config_.k2 = cam["k2"].as<float>(0.0f);
                control_config_.image_width = cam["width"].as<int>(640);
                control_config_.image_height = cam["height"].as<int>(480);
            }
            if (c["gimbal"]) {
                auto& g = c["gimbal"];
                if (g["pitch"]) {
                    auto& p = g["pitch"];
                    control_config_.pitch_P = p["P"].as<float>(8.0f);
                    control_config_.pitch_I = p["I"].as<float>(0.0f);
                    control_config_.pitch_D = p["D"].as<float>(0.5f);
                }
                if (g["yaw"]) {
                    auto& y = g["yaw"];
                    control_config_.yaw_P = y["P"].as<float>(8.0f);
                    control_config_.yaw_I = y["I"].as<float>(0.0f);
                    control_config_.yaw_D = y["D"].as<float>(0.5f);
                }
            }
            if (c["ballistic"]) {
                auto& b = c["ballistic"];
                control_config_.init_velocity = b["init_velocity"].as<float>(28.0f);
                control_config_.gravity = b["gravity"].as<float>(9.81f);
                control_config_.use_ballistic_compensation = b["use_compensation"].as<bool>(true);
            }
        }

        LOG(INFO) << "Configs loaded from " << config_dir;
        return true;
    } catch (const std::exception& e) {
        LOG(ERROR) << "Failed to load configs: " << e.what();
        return false;
    }
}

bool ArmorAimingPipeline::initSensor(Mode mode) {
    mode_ = mode;

    if (mode == Mode::SIMULATION) {
        sensor_ = std::make_unique<SimulatedCameraSource>(640, 480, 60);
        LOG(INFO) << "Initialized simulated camera source";
    } else {
        sensor_ = std::make_unique<CameraSource>(0, 640, 480, 120);
        LOG(INFO) << "Initialized real camera (camera 0)";
    }

    return sensor_->open();
}

bool ArmorAimingPipeline::initDetector() {
    if (mode_ == Mode::SIMULATION) {
        // Use SimDetector for simulation - can generate fake detections
        // or use injectDetections() with ground truth from simulation
        detector_ = DetectorFactory::create(DetectorFactory::Type::SIMULATION);
        if (detector_) {
            detector_->configure(detector_config_);
            detector_->loadModel("sim://");
            detector_loaded_ = true;
            LOG(INFO) << "Simulation mode: SimDetector initialized";
        } else {
            LOG(ERROR) << "Failed to create SimDetector";
            detector_loaded_ = false;
            return false;
        }
        return true;
    }

    // Real mode: load actual detector
    detector_ = std::make_unique<YOLOv8Detector>();
    detector_->configure(detector_config_);

    if (!detector_config_.model_path.empty()) {
        detector_loaded_ = detector_->loadModel(detector_config_.model_path);
        if (!detector_loaded_) {
            LOG(WARNING) << "Failed to load detector model: " << detector_config_.model_path;
            LOG(WARNING) << "Pipeline will run without detection";
        }
    } else {
        LOG(WARNING) << "No model path configured";
    }

    return true;
}

bool ArmorAimingPipeline::init(const std::string& config_dir, Mode mode) {
    LOG(INFO) << "Initializing RM Armor Aiming Pipeline...";

    // Load configs
    if (!loadConfigs(config_dir)) {
        LOG(ERROR) << "Failed to load configs";
        return false;
    }

    // Initialize sensor
    if (!initSensor(mode)) {
        LOG(ERROR) << "Failed to initialize sensor";
        return false;
    }

    // Initialize detector
    if (!initDetector()) {
        LOG(ERROR) << "Failed to initialize detector";
        return false;
    }

    // Initialize tracker
    tracker_.configure(tracker_config_);
    LOG(INFO) << "Tracker initialized with max_age=" << tracker_config_.max_age
              << ", min_hits=" << tracker_config_.min_hits;

    // Initialize control modules
    armor_solver_.configure(control_config_);
    gimbal_ctrl_.configure(control_config_);
    LOG(INFO) << "Control modules initialized";

    // Initialize visualization frame
    vis_frame_ = cv::Mat(480, 640, CV_8UC3, cv::Scalar(20, 20, 20));

    // Save config dir for hot-reload
    config_dir_ = config_dir;
    loadConfigs(config_dir);  // Initialize mtimes

    LOG(INFO) << "Pipeline initialized successfully";
    LOG(INFO) << "Mode: " << (mode == Mode::SIMULATION ? "SIMULATION" : "REAL");
    LOG(INFO) << "Hot-reload: enabled (check every 30 frames)";

    return true;
}

TrackedTarget* ArmorAimingPipeline::selectBestTarget(
    const std::vector<TrackedTarget>& targets) {

    if (targets.empty()) return nullptr;

    const TrackedTarget* best = nullptr;
    float best_score = -1e9f;

    for (const auto& t : targets) {
        if (!t.is_confirmed) continue;

        // Score based on:
        // 1. Priority (higher armor number = higher priority)
        // 2. Confidence
        // 3. Recency (lower time_since_update = better)
        float priority_score = t.armor_id * 10.0f;
        float confidence_score = t.confidence * 20.0f;
        float recency_score = 100.0f / (t.time_since_update + 1);
        float distance_score = -t.position.x * 0.1f;  // Prefer center targets

        float total_score = priority_score + confidence_score + recency_score + distance_score;

        if (total_score > best_score) {
            best_score = total_score;
            best = &t;
        }
    }

    // Note: This returns pointer to element in last_tracks_
    // Caller should copy if needed
    return const_cast<TrackedTarget*>(best);
}

void ArmorAimingPipeline::visualize(
    const cv::Mat& frame,
    const std::vector<ArmorObject>& detections,
    const std::vector<TrackedTarget>& tracks,
    const TrackedTarget* best) {

    if (frame.empty()) return;
    frame.copyTo(vis_frame_);

    // Draw detections
    for (const auto& det : detections) {
        cv::Scalar color = (det.team_color == 0) ?
            cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);
        cv::rectangle(vis_frame_, det.bbox, color, 2);
    }

    // Draw tracks
    for (const auto& t : tracks) {
        if (!t.is_confirmed) continue;

        cv::Scalar color = (t.team_color == 0) ?
            cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);

        // Draw track position
        cv::circle(vis_frame_, t.position, 5, color, -1);

        // Draw predicted position
        if (t.predicted_position.x > 0 && t.predicted_position.y > 0) {
            cv::circle(vis_frame_, t.predicted_position, 3, color, -1);
            cv::line(vis_frame_, t.position, t.predicted_position,
                    cv::Scalar(0, 255, 255), 1);
        }

        // Draw ID
        std::string label = "ID:" + std::to_string(t.track_id);
        if (best && t.track_id == best->track_id) {
            label += " *";
            cv::rectangle(vis_frame_,
                cv::Point(t.position.x - 30, t.position.y - 20),
                cv::Point(t.position.x + 30, t.position.y + 5),
                color, 2);
        }
        cv::putText(vis_frame_, label,
            cv::Point(t.position.x + 8, t.position.y - 8),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
    }

    // Draw info
    std::string info = "FPS: " + std::to_string((int)fps_) +
                      " | Tracks: " + std::to_string(tracks.size()) +
                      " | Target: " + (best ? std::to_string(best->track_id) : "None");
    cv::putText(vis_frame_, info, cv::Point(10, 30),
        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);

    std::string timing = "Detect: " + std::to_string((int)detect_time_ms_) + "ms | " +
                        "Track: " + std::to_string((int)track_time_ms_) + "ms | " +
                        "Control: " + std::to_string((int)control_time_ms_) + "ms";
    cv::putText(vis_frame_, timing, cv::Point(10, 55),
        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
}

void ArmorAimingPipeline::updateFPS() {
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<float>(now - last_frame_time_).count();
    last_frame_time_ = now;

    if (elapsed > 0) {
        fps_ = fps_ * 0.9f + (1.0f / elapsed) * 0.1f;  // EMA smoothing
    }
    frame_count_++;
}

bool ArmorAimingPipeline::step() {
    auto step_start = std::chrono::high_resolution_clock::now();

    // 1. Get frame from sensor
    auto sensor_start = std::chrono::high_resolution_clock::now();
    current_frame_ = sensor_->getFrame();
    if (current_frame_.empty()) {
        LOG(WARNING) << "Failed to get frame";
        return false;
    }

    // 2. Detection
    auto detect_start = std::chrono::high_resolution_clock::now();
    std::vector<ArmorObject> detections;
    if (detector_loaded_) {
        detections = detector_->detect(current_frame_);
    } else {
        // Simulation mode: no real detection
        detections.clear();
    }
    auto detect_end = std::chrono::high_resolution_clock::now();
    detect_time_ms_ = std::chrono::duration<float, std::milli>(
        detect_end - detect_start).count();

    // 3. Tracking (2D or 3D based on config)
    auto track_start = std::chrono::high_resolution_clock::now();
    float dt = 1.0f / fps_;
    if (fps_ < 1) dt = 1.0f / 60.0f;

    std::vector<TrackedTarget> tracks;
    if (tracker_config_.use_3d_kalman && !detections.empty()) {
        // P0: 3D EKF tracking flow
        // Step 3a: Run PnP on each detection to get 3D observations
        std::vector<std::array<float, 3>> pnp_results;  // [yaw, pitch, distance]
        pnp_results.reserve(detections.size());

        for (const auto& det : detections) {
            auto obs = armor_solver_.solve3D(det);
            pnp_results.push_back(obs);
        }

        // Step 3b: 3D EKF tracking with PnP results
        tracks = tracker_.update3D(detections, pnp_results, dt);
    } else {
        // Legacy 2D tracking
        tracks = tracker_.update(detections, dt);
    }

    last_tracks_ = tracks;
    auto track_end = std::chrono::high_resolution_clock::now();
    track_time_ms_ = std::chrono::duration<float, std::milli>(
        track_end - track_start).count();

    // 4. Select best target
    best_target_ = selectBestTarget(tracks);

    // 5. Control
    auto ctrl_start = std::chrono::high_resolution_clock::now();
    GimbalState state;
    state.pitch_angle = last_command_.pitch_target;
    state.yaw_angle = last_command_.yaw_target;

    if (best_target_) {
        // Solve PnP and get angles
        auto [pitch, yaw] = armor_solver_.solve(*best_target_);
        gimbal_ctrl_.setTarget(pitch, yaw);
    }

    last_command_ = gimbal_ctrl_.update(state, dt);
    auto ctrl_end = std::chrono::high_resolution_clock::now();
    control_time_ms_ = std::chrono::duration<float, std::milli>(
        ctrl_end - ctrl_start).count();

    // 6. Visualize
    visualize(current_frame_, detections, tracks, best_target_);

    // 7. Update FPS
    auto step_end = std::chrono::high_resolution_clock::now();
    total_time_ms_ = std::chrono::duration<float, std::milli>(
        step_end - step_start).count();
    updateFPS();

    // 8. Hot-reload check (P0: every 30 frames)
    reload_counter_++;
    if (reload_counter_ >= 30) {
        reload_counter_ = 0;
        reloadConfigs();
    }

    return best_target_ != nullptr;
}

std::vector<TrackedTarget> ArmorAimingPipeline::getTargets() const {
    return last_tracks_;
}

void ArmorAimingPipeline::reset() {
    tracker_.reset();
    gimbal_ctrl_.reset();
    last_command_ = GimbalCommand();
    best_target_ = nullptr;
    frame_count_ = 0;
    fps_ = 0;
}

std::string ArmorAimingPipeline::getInfo() const {
    std::string info = "RM-Armor-Aiming-Pipeline\n";
    info += "Mode: " + std::string(mode_ == Mode::SIMULATION ? "SIMULATION" : "REAL") + "\n";
    info += "FPS: " + std::to_string(fps_) + "\n";
    info += "Tracks: " + std::to_string(last_tracks_.size()) + "\n";
    info += "Best target: " + (best_target_ ?
        std::to_string(best_target_->track_id) : "None") + "\n";
    info += "Total time: " + std::to_string(total_time_ms_) + "ms\n";
    info += "3D EKF: " + std::string(tracker_config_.use_3d_kalman ? "ON" : "OFF") + "\n";
    return info;
}

bool ArmorAimingPipeline::reloadConfigs() {
    namespace fs = std::filesystem;
    bool reloaded = false;

    auto checkAndReload = [&](const std::string& filename) -> bool {
        fs::path p = fs::path(config_dir_) / filename;
        if (!fs::exists(p)) return false;
        auto ftime = fs::last_write_time(p);
        if (config_mtimes_[filename] != ftime) {
            config_mtimes_[filename] = ftime;
            return true;
        }
        return false;
    };

    if (checkAndReload("tracker.yaml")) {
        tracker_.configure(tracker_config_);
        LOG(INFO) << "[HotReload] tracker.yaml, 3D=" << (tracker_config_.use_3d_kalman ? "ON" : "OFF");
        reloaded = true;
    }
    if (checkAndReload("control.yaml")) {
        armor_solver_.configure(control_config_);
        gimbal_ctrl_.configure(control_config_);
        LOG(INFO) << "[HotReload] control.yaml";
        reloaded = true;
    }
    if (checkAndReload("detector.yaml")) {
        if (detector_) detector_->configure(detector_config_);
        LOG(INFO) << "[HotReload] detector.yaml";
        reloaded = true;
    }
    return reloaded;
}

void ArmorAimingPipeline::injectDetections(const std::vector<ArmorObject>& detections) {
    if (mode_ == Mode::SIMULATION && detector_) {
        auto* sim = static_cast<SimDetector*>(detector_.get());
        sim->injectDetections(detections);
        sim->setTargetActive(!detections.empty());
    }
}

}  // namespace rm_aiming
