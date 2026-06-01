#!/usr/bin/env python3
"""
Target Publisher for RM Auto-Aiming Simulation

Publishes target positions for the enemy robot to follow,
creating dynamic test scenarios for the auto-aim system.
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose
from nav_msgs.msg import Odometry
import math
import random

class TargetPublisher(Node):
    def __init__(self):
        super().__init__('target_publisher')
        
        # Declare parameters
        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('movement_type', 'random')
        self.declare_parameter('max_linear_velocity', 1.0)
        self.declare_parameter('max_angular_velocity', 1.5)
        self.declare_parameter('field_bounds_x', [-4.0, 4.0])
        self.declare_parameter('field_bounds_y', [-3.0, 3.0])
        
        # Get parameters
        self.publish_rate = self.get_parameter('publish_rate').value
        self.movement_type = self.get_parameter('movement_type').value
        self.max_linear = self.get_parameter('max_linear_velocity').value
        self.max_angular = self.get_parameter('max_angular_velocity').value
        self.bounds_x = self.get_parameter('field_bounds_x').value
        self.bounds_y = self.get_parameter('field_bounds_y').value
        
        # State
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_yaw = 0.0
        self.time = 0.0
        
        # Publisher for target velocity commands
        self.cmd_pub = self.create_publisher(Twist, '/target/cmd_vel', 10)
        
        # Publisher for target pose (for visualization)
        self.pose_pub = self.create_publisher(Pose, '/target/pose', 10)
        
        # Timer
        self.timer = self.create_timer(
            1.0 / self.publish_rate,
            self.timer_callback
        )
        
        self.get_logger().info(f'Target Publisher started: {self.movement_type} mode')
    
    def timer_callback(self):
        self.time += 1.0 / self.publish_rate
        
        # Generate target based on movement type
        if self.movement_type == 'random':
            self.generate_random_target()
        elif self.movement_type == 'circular':
            self.generate_circular_target()
        elif self.movement_type == 'figure8':
            self.generate_figure8_target()
        else:
            self.generate_random_target()
        
        # Publish velocity command
        cmd = Twist()
        cmd.linear.x = self.max_linear * 0.5
        cmd.linear.y = self.max_linear * 0.3 * math.sin(self.time * 2)
        cmd.angular.z = self.max_angular * 0.5 * math.cos(self.time)
        self.cmd_pub.publish(cmd)
        
        # Publish pose for visualization
        pose = Pose()
        pose.position.x = self.target_x
        pose.position.y = self.target_y
        pose.orientation.z = math.sin(self.target_yaw / 2)
        pose.orientation.w = math.cos(self.target_yaw / 2)
        self.pose_pub.publish(pose)
    
    def generate_random_target(self):
        """Generate random target position"""
        # Occasionally change direction
        if random.random() < 0.02:  # 2% chance per frame
            self.target_x = random.uniform(self.bounds_x[0], self.bounds_x[1])
            self.target_y = random.uniform(self.bounds_y[0], self.bounds_y[1])
            self.target_yaw = random.uniform(-math.pi, math.pi)
    
    def generate_circular_target(self):
        """Generate circular movement target"""
        radius = 2.0
        center_x = 0.0
        center_y = 0.0
        
        self.target_x = center_x + radius * math.cos(self.time * 0.5)
        self.target_y = center_y + radius * math.sin(self.time * 0.5)
        self.target_yaw = self.time * 0.5 + math.pi  # Face tangent direction
    
    def generate_figure8_target(self):
        """Generate figure-8 movement target"""
        scale = 2.0
        
        self.target_x = scale * math.sin(self.time * 0.5)
        self.target_y = scale * 0.5 * math.sin(self.time)
        self.target_yaw = math.atan2(
            scale * 0.5 * math.cos(self.time),
            scale * 0.5 * math.cos(self.time * 0.5)
        )

def main(args=None):
    rclpy.init(args=args)
    node = TargetPublisher()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
