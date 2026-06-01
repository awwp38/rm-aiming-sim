#!/usr/bin/env python3
"""
RM Armor Aiming Simulation Launch File

Launches:
1. Gazebo with RM competition field
2. Robot models with armor targets
3. Camera sensor simulation
4. Image processing node
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # Get package paths
    pkg_share = get_package_share_directory('rm_gazebo_sim')
    
    # World file
    world_file = os.path.join(pkg_share, 'worlds', 'rm_field.world')
    
    # RViz config
    rviz_config = os.path.join(pkg_share, 'config', 'armor_sim.rviz')
    
    # Gazebo models path
    gz_models_path = os.path.join(pkg_share, 'models')
    
    # ============================================================
    # Arguments
    # ============================================================
    gui_arg = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Launch Gazebo GUI'
    )
    
    world_arg = DeclareLaunchArgument(
        'world',
        default_value=world_file,
        description='World file to load'
    )
    
    # ============================================================
    # Environment Setup
    # ============================================================
    set_env_vars_resources = ExecuteProcess(
        cmd=['bash', '-c',
             f'export GAZEBO_MODEL_PATH={gz_models_path}:$GAZEBO_MODEL_PATH && '
             'echo "GAZEBO_MODEL_PATH set"'],
        output='screen'
    )
    
    # ============================================================
    # Gazebo
    # ============================================================
    gazebo = ExecuteProcess(
        cmd=['gazebo', '--verbose', '-s', 'libgazebo_ros_init.so',
             '-s', 'libgazebo_ros_factory.so', LaunchConfiguration('world')],
        output='screen',
        condition=LaunchConfiguration('gui')
    )
    
    gazebo_headless = ExecuteProcess(
        cmd=['gazebo', '--verbose', '-s', 'libgazebo_ros_init.so',
             '-s', 'libgazebo_ros_factory.so', '--headless',
             LaunchConfiguration('world')],
        output='screen',
        condition=LaunchConfiguration('gui').if_equal('false')
    )
    
    # ============================================================
    # Spawn RM Field
    # ============================================================
    spawn_field = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'rm_field',
            '-file', os.path.join(gz_models_path, 'rm_field', 'model.sdf'),
            '-x', '0', '-y', '0', '-z', '0'
        ],
        output='screen'
    )
    
    # ============================================================
    # Spawn Enemy Robot with Armor Targets
    # ============================================================
    spawn_enemy = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'enemy_robot',
            '-file', os.path.join(gz_models_path, 'enemy_robot', 'model.sdf'),
            '-x', '3', '-y', '0', '-z', '0',
            '-Y', '3.14159'  # Face toward us
        ],
        output='screen'
    )
    
    # ============================================================
    # Camera Sensor Node
    # ============================================================
    camera_info_node = Node(
        package='camera_info_manager',
        executable='camera_info_manager_node',
        name='camera_info_manager',
        parameters=[{
            'camera_name': 'rm_camera',
            'file_path': os.path.join(pkg_share, 'config', 'camera_params.yaml')
        }],
        output='screen'
    )
    
    # ============================================================
    # Image Processing / Auto-Aim Node
    # ============================================================
    auto_aim_node = Node(
        package='rm_aiming_sim',
        executable='armor_detector_node',
        name='armor_detector',
        parameters=[{
            'detector_model_path': os.path.join(pkg_share, 'data', 'weights', 'armor.engine'),
            'conf_threshold': 0.5,
            'iou_threshold': 0.4,
            'use_trt': True,
            'camera_topic': '/camera/image_raw',
            'camera_info_topic': '/camera/camera_info'
        }],
        output='screen'
    )
    
    # ============================================================
    # Gimbal Controller Node
    # ============================================================
    gimbal_control_node = Node(
        package='rm_aiming_sim',
        executable='gimbal_control_node',
        name='gimbal_control',
        parameters=[{
            'pitch_P': 8.0,
            'pitch_D': 0.5,
            'yaw_P': 8.0,
            'yaw_D': 0.5,
            'max_angular_velocity': 3.0
        }],
        output='screen'
    )
    
    # ============================================================
    # Target Publisher (for moving targets)
    # ============================================================
    target_publisher_node = Node(
        package='rm_gazebo_sim',
        executable='target_publisher',
        name='target_publisher',
        parameters=[{
            'publish_rate': 50.0,
            'movement_type': 'random',  # 'random', 'circular', 'figure8'
            'max_linear_velocity': 1.0,
            'max_angular_velocity': 1.5
        }],
        output='screen'
    )
    
    # ============================================================
    # RViz (optional)
    # ============================================================
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        condition=LaunchConfiguration('gui'),
        output='screen'
    )
    
    # ============================================================
    # Return Launch Description
    # ============================================================
    return LaunchDescription([
        gui_arg,
        world_arg,
        set_env_vars_resources,
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=spawn_field,
                on_exit=[spawn_enemy]
            )
        ),
        gazebo,
        gazebo_headless,
        spawn_field,
        camera_info_node,
        auto_aim_node,
        gimbal_control_node,
        target_publisher_node,
        rviz_node
    ])
