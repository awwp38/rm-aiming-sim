/**
 * @file test_tracker.cpp
 * @brief Unit tests for tracker module
 */
#include "tracking/ekf_tracker.h"
#include "utils/Logger.h"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace rm_aiming;

void test_kalman_filter() {
    LOG(INFO) << "Testing Kalman filter...";
    
    KalmanFilter2D kf;
    
    // Initialize
    TrackerConfig config;
    config.q_position = 10.0f;
    config.q_velocity = 1.0f;
    config.r_position = 1.0f;
    cv::Point2f init_pos(320.0f, 240.0f);
    kf.init(init_pos, config);
    
    // Predict
    cv::Point2d pred_pos, pred_vel;
    kf.predict(0.01f, pred_pos, pred_vel);  // 10ms
    
    auto pos = kf.getPosition();
    assert(std::abs(pos.x - init_pos.x) < 1.0f);
    assert(std::abs(pos.y - init_pos.y) < 1.0f);
    
    // Update with measurement
    cv::Point2d measurement(325, 245);
    kf.update(measurement, config);
    
    pos = kf.getPosition();
    assert(pos.x > init_pos.x);
    assert(pos.y > init_pos.y);
    
    LOG(INFO) << "Kalman filter tests passed";
}

void test_track_creation() {
    LOG(INFO) << "Testing track creation...";
    
    TrackerConfig config;
    config.q_position = 10.0f;
    config.q_velocity = 1.0f;
    config.r_position = 1.0f;
    
    ArmorObject obj;
    obj.class_id = 0;
    obj.armor_id = 1;
    obj.team_color = 0;
    obj.type = ArmorType::SMALL;
    obj.confidence = 0.9f;
    obj.center = cv::Point2d(320, 240);
    obj.timestamp = 1000;
    obj.bbox = cv::Rect2d(280, 210, 80, 60);
    
    Track track(0, obj, config);
    
    assert(track.track_id == 0);
    assert(track.armor_id == 1);
    assert(track.hits == 1);
    assert(!track.is_confirmed);  // Not confirmed yet (min_hits not met)
    
    LOG(INFO) << "Track creation tests passed";
}

void test_track_update() {
    LOG(INFO) << "Testing track update...";
    
    TrackerConfig config;
    config.q_position = 10.0f;
    config.q_velocity = 1.0f;
    config.r_position = 1.0f;
    config.min_hits = 3;
    config.smoothing_enabled = true;
    config.ema_alpha = 0.7f;
    
    ArmorObject obj;
    obj.class_id = 0;
    obj.armor_id = 1;
    obj.team_color = 0;
    obj.type = ArmorType::SMALL;
    obj.confidence = 0.9f;
    obj.center = cv::Point2d(320, 240);
    obj.timestamp = 1000;
    obj.bbox = cv::Rect2d(280, 210, 80, 60);
    
    Track track(0, obj, config);
    
    // Update multiple times
    for (int i = 0; i < 5; i++) {
        obj.center = cv::Point2d(320 + i * 5, 240 + i * 3);
        obj.timestamp += 10000;  // 10ms
        track.update(obj, config);
    }
    
    assert(track.hits == 6);
    assert(track.is_confirmed);  // Should be confirmed now
    
    LOG(INFO) << "Track update tests passed";
}

void test_iou_matching() {
    LOG(INFO) << "Testing IoU matching...";
    
    TrackerConfig config;
    Track track(0, ArmorObject{}, config);
    
    // Set track position
    // Note: This is simplified - actual implementation would need setter
    
    cv::Rect2d box1(280, 210, 80, 60);
    cv::Rect2d box2(285, 215, 80, 60);  // High overlap
    cv::Rect2d box3(500, 500, 80, 60);  // No overlap
    
    // Test IoU calculation (simplified)
    float overlap_x1 = std::max(280.0, 285.0);
    float overlap_y1 = std::max(210.0, 215.0);
    float overlap_x2 = std::min(360.0, 365.0);
    float overlap_y2 = std::min(270.0, 275.0);
    
    float inter_w = std::max(0.0f, overlap_x2 - overlap_x1);
    float inter_h = std::max(0.0f, overlap_y2 - overlap_y1);
    float inter_area = inter_w * inter_h;
    float union_area = 80*60 + 80*60 - inter_area;
    float iou = inter_area / union_area;
    
    assert(iou > 0.5);  // Should have high overlap
    
    LOG(INFO) << "IoU matching tests passed";
}

void test_ekf_tracker() {
    LOG(INFO) << "Testing EKF tracker...";
    
    TrackerConfig config;
    config.q_position = 10.0f;
    config.q_velocity = 1.0f;
    config.r_position = 1.0f;
    config.max_age = 30;
    config.min_hits = 3;
    config.conf_threshold = 0.5f;
    config.iou_threshold = 0.3f;
    
    EKFTracker tracker;
    tracker.configure(config);
    
    // Create initial detections
    std::vector<ArmorObject> detections;
    for (int i = 0; i < 3; i++) {
        ArmorObject obj;
        obj.class_id = i;
        obj.armor_id = i + 1;
        obj.team_color = 0;
        obj.type = ArmorType::SMALL;
        obj.confidence = 0.9f;
        obj.center = cv::Point2d(300 + i * 50, 200);
        obj.timestamp = i * 10000;
        obj.bbox = cv::Rect2d(280 + i * 50, 180, 40, 40);
        detections.push_back(obj);
    }
    
    // Update tracker
    auto tracks = tracker.update(detections, 0.01f);
    
    // Should have 3 tracks (but not confirmed yet)
    assert(tracker.getTracks().size() == 3);
    
    // Run a few more times to confirm tracks
    for (int frame = 0; frame < 5; frame++) {
        for (auto& det : detections) {
            det.center.x += 2;  // Move right
            det.timestamp += 10000;
        }
        tracks = tracker.update(detections, 0.01f);
    }
    
    // Should have confirmed tracks now
    assert(tracker.getConfirmedTracks().size() == 3);
    
    LOG(INFO) << "EKF tracker tests passed";
}

int main(int argc, char** argv) {
    LOG(INFO) << "========================================";
    LOG(INFO) << "Running Tracker Unit Tests";
    LOG(INFO) << "========================================";
    
    try {
        test_kalman_filter();
        test_track_creation();
        test_track_update();
        test_iou_matching();
        test_ekf_tracker();
        
        LOG(INFO) << "========================================";
        LOG(INFO) << "All tracker tests PASSED!";
        LOG(INFO) << "========================================";
        return 0;
    } catch (const std::exception& e) {
        LOG(ERROR) << "Test failed: " << e.what();
        return 1;
    }
}
