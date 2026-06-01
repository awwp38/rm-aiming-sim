#!/bin/bash
# =============================================================================
# RM Vision Simulation - Quick Start Script
#
# This script launches the complete RM simulation environment:
#   1. Gazebo with RM arena
#   2. ROS/Gazebo bridge
#   3. Vision pipeline (C++)
#
# Prerequisites:
#   - ROS Noetic / ROS2 (Foxy or later)
#   - Gazebo 11+
#   - OpenCV 4.x
#   - Eigen3
#   - CUDA Toolkit (optional, for TensorRT)
#
# Usage:
#   cd rm-aiming-sim
#   ./scripts/run_simulation.sh [--no-gui] [--pipeline-only]
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PROJECT_DIR}/build"
CONFIG_DIR="${PROJECT_DIR}/config"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_err() { echo -e "${RED}[ERROR]${NC} $1"; }

# Parse arguments
NO_GUI=false
PIPELINE_ONLY=false
for arg in "$@"; do
    case $arg in
        --no-gui) NO_GUI=true ;;
        --pipeline-only) PIPELINE_ONLY=true ;;
    esac
done

# =============================================================================
# Step 1: Check dependencies
# =============================================================================
check_dependency() {
    if ! command -v "$1" &> /dev/null; then
        log_warn "$1 not found. $2"
        return 1
    fi
    return 0
}

log_info "Checking dependencies..."
check_dependency "cmake" "CMake is required for building"
check_dependency "python3" "Python3 is required for scripts"

# Check ROS
ROS_DISTRO=""
if [ -n "$ROS_DISTRO" ] || [ -n "$ROS_VERSION" ]; then
    log_info "ROS detected (distro: ${ROS_DISTRO:-unknown})"
else
    log_warn "ROS not detected. Some features may not work."
fi

# Check Gazebo
if command -v gazebo &> /dev/null; then
    GAZEBO_VERSION=$(gazebo --version 2>/dev/null | head -1 || echo "unknown")
    log_info "Gazebo: $GAZEBO_VERSION"
else
    log_warn "Gazebo not found. Install with: sudo apt install gazebo"
fi

# =============================================================================
# Step 2: Build the project
# =============================================================================
build_project() {
    log_info "Building project..."

    if [ ! -d "$BUILD_DIR" ]; then
        mkdir -p "$BUILD_DIR"
    fi

    cd "$BUILD_DIR"

    # Configure
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTS=ON \
        -DBUILD_EXAMPLES=ON \
        -DENABLE_OPENMP=ON

    # Build
    make -j$(nproc)

    log_info "Build complete!"
}

if [ ! -f "${BUILD_DIR}/rm_aiming_main" ]; then
    build_project
else
    log_info "Binary found, skipping build (use 'make' to rebuild)"
fi

# =============================================================================
# Step 3: Set up environment
# =============================================================================
log_info "Setting up environment..."

# Add models to Gazebo path
export GAZEBO_MODEL_PATH="${PROJECT_DIR}/simulation/models:${GAZEBO_MODEL_PATH:-}"

# Source ROS workspace if available
if [ -f "/opt/ros/noetic/setup.bash" ]; then
    source /opt/ros/noetic/setup.bash
elif [ -f "/opt/ros/foxy/setup.bash" ]; then
    source /opt/ros/foxy/setup.bash
elif [ -f "/opt/ros/galactic/setup.bash" ]; then
    source /opt/ros/galactic/setup.bash
fi

# =============================================================================
# Step 4: Launch simulation (if not pipeline-only)
# =============================================================================
if [ "$PIPELINE_ONLY" = false ]; then
    # Launch Gazebo
    log_info "Launching Gazebo..."

    WORLD_FILE="${PROJECT_DIR}/simulation/worlds/rm_arena.world"

    if command -v gazebo &> /dev/null; then
        if [ "$NO_GUI" = true ]; then
            gazebo "$WORLD_FILE" --verbose &
        else
            gazebo "$WORLD_FILE" --verbose &
        fi
        GAZEBO_PID=$!
        sleep 3  # Wait for Gazebo to load
    else
        log_warn "Skipping Gazebo (not installed)"
    fi
fi

# =============================================================================
# Step 5: Launch vision pipeline
# =============================================================================
log_info "Launching vision pipeline..."

cd "$PROJECT_DIR"

# Run in simulation mode
"${BUILD_DIR}/rm_aiming_main" \
    --mode simulation \
    --config "$CONFIG_DIR" \
    2>&1 | tee "${PROJECT_DIR}/logs/pipeline.log" &

PIPELINE_PID=$!

log_info "Pipeline PID: $PIPELINE_PID"
log_info "Pipeline running in simulation mode"
log_info ""
log_info "Controls:"
log_info "  ESC/Q - Quit"
log_info "  Space - Pause"
log_info ""
log_info "Press Ctrl+C to stop all processes"

# =============================================================================
# Step 6: Wait for pipeline
# =============================================================================
trap "kill $PIPELINE_PID 2>/dev/null; kill $GAZEBO_PID 2>/dev/null; exit" EXIT

wait $PIPELINE_PID
