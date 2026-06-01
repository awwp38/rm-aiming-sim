#!/bin/bash
#========================================
# RM Auto-Aiming Simulation Setup Script
#========================================

set -e

echo "========================================"
echo "  RM Auto-Aiming Simulation Setup"
echo "========================================"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

#========================================
# 1. Check ROS2 Installation
# ========================================
echo -e "\n${YELLOW}[1/6] Checking ROS2 installation...${NC}"

if [ -z "$ROS_DISTRO" ]; then
    echo -e "${RED}Error: ROS2 is not installed or sourced${NC}"
    echo "Please install ROS2 Jazzy: https://docs.ros.org/en/jazzy/Installation.html"
    exit 1
fi

echo -e "${GREEN}Found ROS2: $ROS_DISTRO${NC}"

#========================================
# 2. Install System Dependencies
# ========================================
echo -e "\n${YELLOW}[2/6] Installing system dependencies...${NC}"

# Common dependencies
sudo apt update -qq
sudo apt install -y -qq \
    build-essential \
    cmake \
    git \
    libeigen3-dev \
    libopencv-dev \
    python3-colcon-common-extensions \
    python3-pip \
    python3-pybind11-dev \
    libyaml-cpp-dev

# Gazebo (if not installed)
if ! command -v gazebo &> /dev/null; then
    echo "Installing Gazebo..."
    sudo apt install -y -qq gazebo libgazebo11-dev
fi

echo -e "${GREEN}System dependencies installed${NC}"

#========================================
# 3. Install CUDA & TensorRT (Optional)
# ========================================
echo -e "\n${YELLOW}[3/6] Checking CUDA & TensorRT...${NC}"

if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}CUDA detected:${NC}"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    
    # Check for TensorRT
    if [ -d "/usr/local/tensorrt" ]; then
        echo -e "${GREEN}TensorRT found${NC}"
        export TENSORRT_ROOT=/usr/local/tensorrt
    else
        echo -e "${YELLOW}TensorRT not found (detector will use CPU)${NC}"
    fi
else
    echo -e "${YELLOW}CUDA not detected (will use CPU mode)${NC}"
fi

#========================================
# 4. Create ROS2 Workspace
# ========================================
echo -e "\n${YELLOW}[4/6] Setting up ROS2 workspace...${NC}"

WORKSPACE_DIR="$HOME/rm_ws"
SIM_PKG_DIR="$WORKSPACE_DIR/src/rm_gazebo_sim"

if [ ! -d "$WORKSPACE_DIR" ]; then
    mkdir -p "$WORKSPACE_DIR/src"
    cd "$WORKSPACE_DIR"
    source /opt/ros/${ROS_DISTRO}/setup.bash
    colcon build --symlink-install
    echo -e "${GREEN}Workspace created at $WORKSPACE_DIR${NC}"
else
    echo -e "${GREEN}Workspace already exists at $WORKSPACE_DIR${NC}"
fi

# Copy simulation package
if [ -d "$(dirname "$0")/rm_gazebo" ]; then
    cp -r "$(dirname "$0")/rm_gazebo" "$SIM_PKG_DIR"
    echo -e "${GREEN}Simulation package copied${NC}"
fi

#========================================
# 5. Build Packages
# ========================================
echo -e "\n${YELLOW}[5/6] Building ROS2 packages...${NC}"

cd "$WORKSPACE_DIR"
source /opt/ros/${ROS_DISTRO}/setup.bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

echo -e "${GREEN}Packages built successfully${NC}"

#========================================
# 6. Environment Setup
# ========================================
echo -e "\n${YELLOW}[6/6] Finalizing setup...${NC}"

# Add to bashrc
SETUP_LINE="source $WORKSPACE_DIR/install/setup.bash"
if ! grep -q "$SETUP_LINE" ~/.bashrc 2>/dev/null; then
    echo "$SETUP_LINE" >> ~/.bashrc
    echo -e "${GREEN}Added workspace to ~/.bashrc${NC}"
fi

echo ""
echo "========================================"
echo -e "${GREEN}  Setup Complete!${NC}"
echo "========================================"
echo ""
echo "To start the simulation:"
echo "  1. source ~/rm_ws/install/setup.bash"
echo "  2. ros2 launch rm_gazebo_sim armor_sim.launch.py"
echo ""
echo "Or use the quick start script:"
echo "  ./scripts/quick_start.sh"
echo ""
