"""
promp_demo.launch.py
--------------------
Starts robot control + MoveIt + RViz and then runs the ProMP demo node.
Run after steps 1 & 2 are up, or use this all-in-one file.
"""
import os
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def load_yaml(pkg, path):
    return yaml.safe_load(open(os.path.join(get_package_share_directory(pkg), path)))


def generate_launch_description():
    ur_bringup_dir = get_package_share_directory("ur_bringup")
    our_pkg_dir    = get_package_share_directory("ur5_motion_planning")
    ur_type = "ur5"

    # Use our minimal fake control launch (no controller_stopper)
    ur5_control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([our_pkg_dir, "/launch/fake_ur5_control.launch.py"]),
    )

    # Use our custom RViz config that has the Marker display pre-configured
    our_rviz_config = os.path.join(our_pkg_dir, "rviz", "promp_demo.rviz")

    ur_moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([ur_bringup_dir, "/launch/ur_moveit.launch.py"]),
        launch_arguments={
            "ur_type": ur_type, "robot_ip": "0.0.0.0",
            "use_fake_hardware": "true", "launch_rviz": "false",
        }.items(),
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_promp",
        output="log",
        arguments=["-d", our_rviz_config],
        parameters=[
            {"robot_description": Command([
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
            ])},
            {"robot_description_semantic": Command([
                PathJoinSubstitution([FindExecutable(name="xacro")]),
                " ",
                PathJoinSubstitution([FindPackageShare("ur_moveit_config"), "srdf", "ur.srdf.xacro"]),
                " name:=ur",
            ])},
            {"robot_description_kinematics": load_yaml("ur_moveit_config", "config/kinematics.yaml")},
            load_yaml("ur_moveit_config", "config/ompl_planning.yaml"),
        ],
    )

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

    promp_node = TimerAction(
        period=6.0,
        actions=[Node(
            package="ur5_motion_planning",
            executable="promp_ur5_demo",
            name="promp_ur5_demo",
            output="screen",
            parameters=[
                {"robot_description": robot_description_content},
                {"robot_description_semantic": Command([
                    PathJoinSubstitution([FindExecutable(name="xacro")]),
                    " ",
                    PathJoinSubstitution([FindPackageShare("ur_moveit_config"), "srdf", "ur.srdf.xacro"]),
                    " name:=ur",
                ])},
                {"robot_description_kinematics": load_yaml("ur_moveit_config", "config/kinematics.yaml")},
            ],
        )],
    )

    return LaunchDescription([ur5_control, ur_moveit, rviz_node, promp_node])
