"""
fake_ur5_control.launch.py
--------------------------
Minimal ros2_control bringup for UR5 with fake hardware.
Deliberately excludes controller_stopper_node and dashboard_client
(both from ur_robot_driver) which stop the joint_trajectory_controller
when no real robot is connected.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ur_type = "ur5"

    # ── Robot description (URDF with fake hardware) ────────────────────────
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
        " safety_limits:=true",
        " safety_pos_margin:=0.15",
        " safety_k_position:=20",
        " name:=ur",
        " use_fake_hardware:=true",
        " fake_sensor_commands:=false",
        " script_filename:=/dev/null",
        " input_recipe_filename:=/dev/null",
        " output_recipe_filename:=/dev/null",
    ])
    robot_description = {"robot_description": robot_description_content}

    # ── Nodes ──────────────────────────────────────────────────────────────

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[robot_description],
    )

    ros2_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[
            robot_description,
            PathJoinSubstitution([FindPackageShare("ur_bringup"), "config", "ur_controllers.yaml"]),
        ],
        output="screen",
    )

    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_transform_publisher",
        output="log",
        arguments=["0", "0", "0", "0", "0", "0", "world", "base_link"],
    )

    # Spawn joint_state_broadcaster first
    jsb_spawner = Node(
        package="controller_manager",
        executable="spawner.py",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
        output="screen",
    )

    # Spawn joint_trajectory_controller after joint_state_broadcaster is active
    jtc_spawner = Node(
        package="controller_manager",
        executable="spawner.py",
        arguments=["joint_trajectory_controller", "-c", "/controller_manager"],
        output="screen",
    )

    delay_jtc = RegisterEventHandler(
        event_handler=OnProcessExit(target_action=jsb_spawner, on_exit=[jtc_spawner])
    )

    return LaunchDescription([
        robot_state_publisher,
        ros2_control_node,
        static_tf,
        jsb_spawner,
        delay_jtc,
    ])
