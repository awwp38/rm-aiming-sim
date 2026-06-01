#!/bin/bash
#========================================
# Quick Start Script for RM Simulation
#========================================

set -e

echo "========================================"
echo "  RM Auto-Aiming Quick Start"
echo "========================================"

# Check if workspace exists
WORKSPACE_DIR="$HOME/rm_ws"
if [ ! -d "$WORKSPACE_DIR" ]; then
    echo "Workspace not found. Running setup..."
    ./simulation/rm_gazebo/scripts/setup_sim.sh
fi

# Source workspace
echo "Sourcing workspace..."
source "$WORKSPACE_DIR/install/setup.bash"

# Parse arguments
MODE="${1:-sim}"  # Default to simulation mode

if [ "$MODE" == "sim" ]; then
    echo "Starting simulation mode..."
    ros2 launch rm_gazebo_sim armor_sim.launch.py gui:=true
elif [ "$MODE" == "headless" ]; then
    echo "Starting headless mode..."
    ros2 launch rm_gazebo_sim armor_sim.launch.py gui:=false
elif [ "$MODE" == "test" ]; then
    echo "Running tests..."
    cd "$WORKSPACE_DIR"
    colcon test --event-handlers console_direct+
else
    echo "Usage: $0 [sim|headless|test]"
    echo "  sim      - Launch simulation with GUI"
    echo "  headless - Launch simulation without GUI"
    echo "  test     - Run tests"
fi
