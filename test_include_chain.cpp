// Test full include chain
#include "detection/detector.h"
#include "detection/yolo_detector.h"
#include "tracking/ekf_tracker.h"
#include "control/armor_solver.h"
#include "control/gimbal_controller.h"
#include "simulation/sensor_source.h"
#include "utils/types.h"
#include "utils/Logger.h"
#include <memory>
#include <chrono>
#include <filesystem>
#include <map>

// Test chrono in this context
std::chrono::steady_clock::time_point test_tp = std::chrono::steady_clock::now();

int main() { return 0; }
