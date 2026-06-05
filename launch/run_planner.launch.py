"""
run_planner.launch.py
---------------------
Launches ONLY the motion planning node (with robot_description injected).
Use this AFTER steps 1 and 2 are already running:
  Terminal 1: ros2 launch ur_bringup ur5.launch.py robot_ip:=0.0.0.0 use_fake_hardware:=true
  Terminal 2: ros2 launch ur_bringup ur_moveit.launch.py ur_type:=ur5 robot_ip:=0.0.0.0 use_fake_hardware:=true launch_rviz:=true
  Terminal 3: ros2 launch ur5_motion_planning run_planner.launch.py
"""
import os
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def load_yaml(package_name, file_path):
    pkg = get_package_share_directory(package_name)
    with open(os.path.join(pkg, file_path)) as f:
        return yaml.safe_load(f)


def generate_launch_description():
    ur_type = "ur5"

    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([FindPackageShare("ur_description"), "urdf", "ur.urdf.xacro"]),
        " robot_ip:=0.0.0.0",
        " joint_limit_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", ur_type, "joint_limits.yaml"]),
        " kinematics_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", ur_type, "default_kinematics.yaml"]),
        " physical_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", ur_type, "physical_parameters.yaml"]),
        " visual_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", ur_type, "visual_parameters.yaml"]),
        " safety_limits:=true safety_pos_margin:=0.15 safety_k_position:=20",
        " name:=ur use_fake_hardware:=true fake_sensor_commands:=false",
    ])

    robot_description_semantic_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([FindPackageShare("ur_moveit_config"), "srdf", "ur.srdf.xacro"]),
        " name:=ur",
    ])

    return LaunchDescription([
        Node(
            package="ur5_motion_planning",
            executable="motion_planning_node",
            name="ur5_motion_planner",
            output="screen",
            parameters=[
                {"robot_description":          robot_description_content},
                {"robot_description_semantic": robot_description_semantic_content},
                {"robot_description_kinematics": load_yaml("ur_moveit_config", "config/kinematics.yaml")},
            ],
        )
    ])
