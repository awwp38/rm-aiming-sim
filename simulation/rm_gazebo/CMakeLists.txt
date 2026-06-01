cmake_minimum_required(VERSION 3.16)
project(rm_gazebo_sim)

# ============================================================
# RM Gazebo Simulation Package
# For RoboMaster Armor Auto-Aiming System
# ============================================================

# Standard ROS2 package
if(NOT DEFINED AMENT_PREFIX_PATH)
    cmake_minimum_required(VERSION 3.8)
    project(rm_gazebo_sim)

    if(NOT CMAKE_CXX_STANDARD)
        set(CMAKE_CXX_STANDARD 17)
    endif()

    if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_compile_options(-Wall -Wextra -Wpedantic)
    endif()

    # Find dependencies
    find_package(ament_cmake REQUIRED)
    find_package(rclcpp REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package geometry_msgs REQUIRED)
    find_package(std_msgs REQUIRED)
    find_package(cv_bridge REQUIRED)
    find_package(image_transport REQUIRED)

    # OpenCV
    find_package(OpenCV REQUIRED)

    # Installation
    install(DIRECTORY
        launch
        worlds
        models
        config
        scripts
        DESTINATION share/${PROJECT_NAME}/
    )

    ament_package()
endif()
