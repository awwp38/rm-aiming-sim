/**
 * @file main.cpp
 * @brief Main entry point for RM Armor Aiming System
 */
#include "armor_aiming_pipeline.h"
#include "utils/Logger.h"
#include <iostream>
#include <csignal>
#include <atomic>

using namespace rm_aiming;

// Global flag for graceful shutdown
std::atomic<bool> g_running(true);

void signal_handler(int) {
    g_running = false;
}

void printUsage(const char* prog) {
    std::cout << "RM Armor Aiming System\n";
    std::cout << "Usage: " << prog << " [options]\n";
    std::cout << "\nOptions:\n";
    std::cout << "  --mode <sim|real>    Run mode: simulation or real (default: sim)\n";
    std::cout << "  --config <dir>       Config directory (default: config)\n";
    std::cout << "  --video <path>       Video source (for testing)\n";
    std::cout << "  --no-display         Disable visualization window\n";
    std::cout << "  --help               Show this help\n";
}

int main(int argc, char** argv) {
    // Parse arguments
    std::string config_dir = "config";
    ArmorAimingPipeline::Mode mode = ArmorAimingPipeline::Mode::SIMULATION;
    std::string video_path;
    bool display = true;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "real") mode = ArmorAimingPipeline::Mode::REAL;
            else mode = ArmorAimingPipeline::Mode::SIMULATION;
        } else if (arg == "--config" && i + 1 < argc) {
            config_dir = argv[++i];
        } else if (arg == "--video" && i + 1 < argc) {
            video_path = argv[++i];
        } else if (arg == "--no-display") {
            display = false;
        } else if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
    }

    // Register signal handler
    std::signal(SIGINT, signal_handler);

    std::cout << "\n";
    std::cout << "========================================\n";
    std::cout << "  RM Armor Aiming System\n";
    std::cout << "========================================\n";
    std::cout << "  Mode:   " << (mode == ArmorAimingPipeline::Mode::SIMULATION ?
                               "SIMULATION" : "REAL") << "\n";
    std::cout << "  Config: " << config_dir << "\n";
    std::cout << "  Display: " << (display ? "ON" : "OFF") << "\n";
    std::cout << "========================================\n\n";

    // Create and initialize pipeline
    ArmorAimingPipeline pipeline;

    if (!pipeline.init(config_dir, mode)) {
        std::cerr << "Failed to initialize pipeline\n";
        return 1;
    }

    std::cout << "Pipeline initialized. Press Ctrl+C to stop.\n\n";

    // Main loop
    int frame_count = 0;
    auto loop_start = std::chrono::steady_clock::now();

    while (g_running) {
        bool has_target = pipeline.step();

        if (display) {
            cv::Mat vis = pipeline.getVisualization();
            if (!vis.empty()) {
                cv::imshow("RM Armor Aiming", vis);
                int key = cv::waitKey(1);
                if (key == 27 || key == 'q') {  // ESC or Q
                    break;
                }
            }
        }

        frame_count++;
        if (frame_count % 60 == 0) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration<float>(now - loop_start).count();
            std::cout << "\r"
                      << "FPS: " << (int)pipeline.getFPS()
                      << " | Target: " << (has_target ?
                          "LOCKED" : "SEARCHING")
                      << " | Time: " << (int)pipeline.getProcessingTime() << "ms"
                      << "          " << std::flush;
        }
    }

    std::cout << "\n\nShutting down...\n";

    if (display) {
        cv::destroyAllWindows();
    }

    std::cout << "Total frames: " << frame_count << "\n";
    std::cout << "Done.\n";

    return 0;
}
