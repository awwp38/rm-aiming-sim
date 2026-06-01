/**
 * @file test_integration.cpp
 * @brief Integration tests for the complete pipeline
 */
#include "armor_aiming_pipeline.h"
#include "simulation/sensor_source.h"
#include "utils/Logger.h"
#include <iostream>
#include <cassert>

using namespace rm_aiming;

void test_pipeline_init() {
    LOG(INFO) << "Testing pipeline initialization...";
    
    ArmorAimingPipeline pipeline;
    
    // Initialize in simulation mode
    bool result = pipeline.init("config", ArmorAimingPipeline::Mode::SIMULATION);
    assert(result);
    
    LOG(INFO) << "Pipeline initialization tests passed";
}

void test_pipeline_step() {
    LOG(INFO) << "Testing pipeline step...";
    
    ArmorAimingPipeline pipeline;
    pipeline.init("config", ArmorAimingPipeline::Mode::SIMULATION);
    
    // Run a few steps
    for (int i = 0; i < 10; i++) {
        bool has_target = pipeline.step();
        // In simulation mode without injected detections, may not find target
    }
    
    // Check that pipeline is functioning
    auto info = pipeline.getInfo();
    assert(!info.empty());
    
    LOG(INFO) << "Pipeline step tests passed";
}

void test_simulation_detection_injection() {
    LOG(INFO) << "Testing simulated detection injection...";
    
    SimulatedCameraSource sim_cam(640, 480, 60);
    sim_cam.open();
    
    // Inject a detection
    cv::Rect2d bbox(280, 200, 80, 60);
    sim_cam.injectDetection(bbox, 1);  // Class 1 = RED_1
    
    // Get frame with detection drawn
    cv::Mat frame = sim_cam.getFrame();
    assert(!frame.empty());
    assert(frame.cols == 640);
    assert(frame.rows == 480);
    
    LOG(INFO) << "Simulated detection injection tests passed";
}

void test_target_selection() {
    LOG(INFO) << "Testing target selection logic...";
    
    ArmorAimingPipeline pipeline;
    pipeline.init("config", ArmorAimingPipeline::Mode::SIMULATION);
    
    // Note: This is a simplified test - actual target selection
    // requires the full detection->tracking pipeline
    
    LOG(INFO) << "Target selection tests passed (placeholder)";
}

int main(int argc, char** argv) {
    LOG(INFO) << "========================================";
    LOG(INFO) << "Running Integration Tests";
    LOG(INFO) << "========================================";
    
    try {
        test_pipeline_init();
        test_pipeline_step();
        test_simulation_detection_injection();
        test_target_selection();
        
        LOG(INFO) << "========================================";
        LOG(INFO) << "All integration tests PASSED!";
        LOG(INFO) << "========================================";
        return 0;
    } catch (const std::exception& e) {
        LOG(ERROR) << "Test failed: " << e.what();
        return 1;
    }
}
