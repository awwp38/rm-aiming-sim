#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Launch script for RM simulation
Usage:
    ros2 launch simulation/launch/sim.launch.py
    roslaunch simulation/launch/sim.launch
"""

import os
import sys
import subprocess
import time
import signal

# Try to detect ROS version
def detect_ros_version():
    try:
        result = subprocess.run(
            ['ros2', 'pkg', 'executables', 'gazebo_ros'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return 2
    except:
        pass
    try:
        result = subprocess.run(
            ['rospack', 'find', 'gazebo_ros'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return 1
    except:
        pass
    return None

def launch_gazebo():
    """Launch Gazebo with the RM arena world"""
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    world_file = os.path.join(pkg_dir, 'worlds', 'rm_arena.world')
    model_path = os.path.join(pkg_dir, 'models')

    env = os.environ.copy()
    # Add models to GAZEBO_MODEL_PATH
    existing_path = env.get('GAZEBO_MODEL_PATH', '')
    if existing_path:
        env['GAZEBO_MODEL_PATH'] = f'{model_path}:{existing_path}'
    else:
        env['GAZEBO_MODEL_PATH'] = model_path

    # Try different launch methods
    ros_version = detect_ros_version()

    if ros_version == 2:
        print("[Launch] Using ROS2")
        # ROS2 launch
        cmd = [
            'ros2', 'launch', 'gazebo_ros', 'gzserver.launch.py',
            'world_pose:=file://' + world_file,
            'extra_gazebo_args:='
        ]
    else:
        print("[Launch] Using ROS1")
        # ROS1 launch - use gazebo_ros.launch
        cmd = [
            'roslaunch', 'gazebo_ros', 'empty_world.launch',
            'world_name:=' + world_file
        ]

    print(f"[Launch] Starting Gazebo: {' '.join(cmd)}")
    return subprocess.Popen(cmd, env=env)

def launch_ros_bridge():
    """Launch the Gazebo-ROS bridge node"""
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bridge_src = os.path.join(pkg_dir, 'gazebo', 'gazebo_ros_bridge')

    # Check if catkin_make/colcon build needed
    if os.path.exists(bridge_src.replace('.cpp', '.so')):
        cmd = ['rosrun', 'rm_aiming_sim', 'gazebo_ros_bridge']
    else:
        print("[Launch] Bridge not compiled yet, skipping")

    try:
        return subprocess.Popen(cmd)
    except FileNotFoundError:
        print("[Launch] rosrun not found, bridge node not started")
        return None

def launch_vision_pipeline(mode='simulation'):
    """Launch the vision pipeline"""
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_dir = os.path.join(pkg_dir, '..', 'build')

    if not os.path.exists(os.path.join(build_dir, 'rm_aiming_main')):
        print("[Launch] Pipeline not built yet")
        print(f"[Launch] Build with: cd {build_dir} && cmake .. && make")
        return None

    cmd = [
        os.path.join(build_dir, 'rm_aiming_main'),
        '--mode', mode,
        '--config', os.path.join(pkg_dir, 'config'),
    ]

    print(f"[Launch] Starting vision pipeline: {' '.join(cmd)}")
    return subprocess.Popen(cmd)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Launch RM simulation')
    parser.add_argument('--gazebo', action='store_true', default=True,
                        help='Launch Gazebo')
    parser.add_argument('--bridge', action='store_true', default=True,
                        help='Launch ROS bridge')
    parser.add_argument('--pipeline', action='store_true', default=True,
                        help='Launch vision pipeline')
    parser.add_argument('--mode', default='simulation',
                        choices=['simulation', 'real'],
                        help='Pipeline mode')
    args = parser.parse_args()

    processes = []

    def cleanup(signum=None, frame=None):
        print("\n[Launch] Shutting down...")
        for p in processes:
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    if args.gazebo:
        p = launch_gazebo()
        if p:
            processes.append(p)
            time.sleep(3)  # Wait for Gazebo to start
        else:
            print("[Launch] Failed to launch Gazebo")

    if args.bridge:
        p = launch_ros_bridge()
        if p:
            processes.append(p)

    if args.pipeline:
        p = launch_vision_pipeline(args.mode)
        if p:
            processes.append(p)

    print("\n[Launch] All systems started. Press Ctrl+C to stop.")

    # Wait for all processes
    try:
        for p in processes:
            if p:
                p.wait()
    except KeyboardInterrupt:
        cleanup()

if __name__ == '__main__':
    main()
