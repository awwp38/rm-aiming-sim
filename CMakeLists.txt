cmake_minimum_required(VERSION 3.16)
project(rm_aiming_sim VERSION 1.0.0 LANGUAGES CXX)

# ============================================================
# Compiler Settings
# ============================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Release optimizations by default
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Print build type
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# ============================================================
# Find Packages
# ============================================================

# OpenCV
find_package(OpenCV REQUIRED)
if(OpenCV_FOUND)
    message(STATUS "OpenCV version: ${OpenCV_VERSION}")
    message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
else()
    message(FATAL_ERROR "OpenCV not found!")
endif()

# Check if OpenCV DNN module is available
# (requires opencv built with opencv/*:dnn=True + protobuf dependency)
include(CheckIncludeFileCXX)
check_include_file_cxx("opencv2/dnn.hpp" HAVE_OPENCV_DNN)
if(HAVE_OPENCV_DNN)
    message(STATUS "OpenCV DNN: FOUND (ONNX inference via OpenCV DNN available)")
    add_compile_definitions(HAVE_OPENCV_DNN=1)
else()
    message(WARNING "OpenCV DNN: NOT AVAILABLE - using simulation-only mode.")
    message(WARNING "  To enable ONNX inference, rebuild OpenCV with protobuf dependency:")
    message(WARNING "  conan install . -o opencv/*:dnn=True")
endif()

# Eigen3 (for Kalman filter) - header-only, use find_path since Conan eigen has no CMake config
find_path(EIGEN3_INCLUDE_DIR "Eigen/Core"
    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/include" "$ENV{EIGEN3_ROOT}"
    PATHS "$ENV{CONAN_INCLUDE_DIRS_EIGEN}"
    DOC "Eigen3 include directory"
)
if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen3 headers not found! Please install Eigen3 or set EIGEN3_INCLUDE_DIR.")
endif()
message(STATUS "Eigen3 include: ${EIGEN3_INCLUDE_DIR}")

# YAML-CPP
find_package(yaml-cpp QUIET)
if(yaml-cpp_FOUND)
    message(STATUS "yaml-cpp found")
else()
    message(WARNING "yaml-cpp not found - using dummy yaml parser")
    set(YAML_CPP_FOUND FALSE)
endif()

# CUDA (optional)
find_package(CUDAToolkit)
if(CUDAToolkit_FOUND)
    message(STATUS "CUDA found: ${CUDAToolkit_VERSION}")
    set(USE_CUDA OFF)
else()
    message(STATUS "CUDA not found, building without GPU support")
    set(USE_CUDA OFF)
endif()

# TensorRT (optional)
find_path(TENSORRT_INCLUDE NAMES NvInfer.h)
if(TENSORRT_INCLUDE)
    message(STATUS "TensorRT found")
    set(USE_TENSORRT ON)
    include_directories(${TENSORRT_INCLUDE})
else()
    message(STATUS "TensorRT not found, detector will use CPU fallback")
    set(USE_TENSORRT OFF)
endif()

# ============================================================
# Options
# ============================================================
option(BUILD_TESTS "Build test programs" ON)
option(BUILD_EXAMPLES "Build example programs" ON)
option(ENABLE_OPENMP "Enable OpenMP parallelization" ON)

if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
        message(STATUS "OpenMP enabled")
    endif()
endif()

# ============================================================
# Include Directories
# ============================================================
include_directories(
    ${CMAKE_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
)
if(yaml-cpp_FOUND)
    include_directories(${YAML_CPP_INCLUDE_DIRS})
endif()

# ============================================================
# Source Files
# ============================================================

# Core library sources
set(LIB_SOURCES
    armor_aiming_pipeline.cpp
    detection/detector_factory.cpp
    detection/yolo_detector.cpp
    detection/sim_detector.cpp
    tracking/ekf_tracker.cpp
    control/armor_solver.cpp
    control/gimbal_controller.cpp
    simulation/sensor_source.cpp
)

# Headers
set(LIB_HEADERS
    utils/types.h
    utils/Logger.h
    detection/detector.h
    detection/yolo_detector.h
    tracking/ekf_tracker.h
    tracking/hungarian.h
    control/armor_solver.h
    control/gimbal_controller.h
    simulation/sensor_source.h
    armor_aiming_pipeline.h
)

# ============================================================
# Build Library
# ============================================================
add_library(rm_aiming_core STATIC ${LIB_SOURCES} ${LIB_HEADERS})

target_include_directories(rm_aiming_core PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(rm_aiming_core PUBLIC
    ${OpenCV_LIBS}
)
# Eigen3 is header-only - add include dir directly
target_include_directories(rm_aiming_core PUBLIC ${EIGEN3_INCLUDE_DIR})
if(yaml-cpp_FOUND)
    target_link_libraries(rm_aiming_core PUBLIC yaml-cpp)
endif()

if(USE_TENSORRT)
    target_link_libraries(rm_aiming_core PUBLIC
        nvinfer
        nvinfer_plugin
    )
endif()

if(CUDAToolkit_FOUND AND USE_CUDA)
    target_link_libraries(rm_aiming_core PUBLIC
        CUDA::cudart
    )
    target_compile_definitions(rm_aiming_core PUBLIC USE_CUDA)
endif()

# Optimization flags
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(rm_aiming_core PRIVATE
        -O3
        -march=native
        -ffast-math
    )
endif()

# ============================================================
# Build Main Executable
# ============================================================
add_executable(rm_aiming_main main.cpp)
target_link_libraries(rm_aiming_main PRIVATE rm_aiming_core)

# Installation
install(TARGETS rm_aiming_main rm_aiming_core
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY config/
    DESTINATION etc/rm_aiming
    FILES_MATCHING PATTERN "*.yaml"
)

install(DIRECTORY data/
    DESTINATION share/rm_aiming/data
)

# ============================================================
# Tests
# ============================================================
if(BUILD_TESTS)
    enable_testing()
    
    # Test detector
    add_executable(test_detector 
        test/test_detector.cpp
        test/test_utils.cpp
    )
    target_link_libraries(test_detector PRIVATE rm_aiming_core)
    add_test(NAME DetectorTests COMMAND test_detector)
    
    # Test tracker
    add_executable(test_tracker 
        test/test_tracker.cpp
        test/test_utils.cpp
    )
    target_link_libraries(test_tracker PRIVATE rm_aiming_core)
    add_test(NAME TrackerTests COMMAND test_tracker)
    
    # Test control
    add_executable(test_control 
        test/test_control.cpp
    )
    target_link_libraries(test_control PRIVATE rm_aiming_core)
    add_test(NAME ControlTests COMMAND test_control)
    
    # Integration test
    add_executable(test_integration 
        test/test_integration.cpp
    )
    target_link_libraries(test_integration PRIVATE rm_aiming_core)
    add_test(NAME IntegrationTests COMMAND test_integration)

    add_executable(test_simulation
        test/test_simulation.cpp
        test/test_utils.cpp
    )
    target_link_libraries(test_simulation PRIVATE rm_aiming_core)
    add_test(NAME SimulationAccuracyTests COMMAND test_simulation)
endif()

# ============================================================
# Gazebo Plugin (optional - requires Gazebo SDK on Linux/ROS2)
# ============================================================
find_package(gazebo QUIET)
if(gazebo_FOUND AND UNIX)
    message(STATUS "Gazebo found - will build detection plugin")

    add_library(rm_detection_plugin SHARED
        simulation/gazebo/rm_detection_plugin.cpp
    )
    target_link_libraries(rm_detection_plugin
        gazebo::gazebo
        ${GAZEBO_LIBRARIES}
    )
    target_include_directories(rm_detection_plugin PUBLIC
        ${GAZEBO_INCLUDE_DIRS}
    )
    set_target_properties(rm_detection_plugin PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/plugins
    )
    install(TARGETS rm_detection_plugin
        LIBRARY DESTINATION lib/rm_aiming
    )
    message(STATUS "Gazebo plugin: rm_detection_plugin")
endif()

# ============================================================
# Print Summary
# ============================================================
message(STATUS "")
message(STATUS "========================================")
message(STATUS "RM Aiming Simulation Build Summary")
message(STATUS "========================================")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "OpenCV: ${OpenCV_VERSION}")
message(STATUS "Eigen3: ${EIGEN3_INCLUDE_DIR}")
message(STATUS "CUDA: ${USE_CUDA}")
message(STATUS "TensorRT: ${USE_TENSORRT}")
message(STATUS "Tests: ${BUILD_TESTS}")
message(STATUS "========================================")
