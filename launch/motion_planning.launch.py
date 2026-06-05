from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    ur_bringup_dir    = get_package_share_directory("ur_bringup")
    our_pkg_dir       = get_package_share_directory("ur5_motion_planning")

    # ── 1. UR5 ros2_control stack (fake hardware, no controller_stopper) ───
    ur5_control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([our_pkg_dir, "/launch/fake_ur5_control.launch.py"]),
    )

    # ── 2. MoveIt + RViz ────────────────────────────────────────────────────
    ur_moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([ur_bringup_dir, "/launch/ur_moveit.launch.py"]),
        launch_arguments={
            "ur_type":           "ur5",
            "robot_ip":          "0.0.0.0",
            "use_fake_hardware": "true",
            "launch_rviz":       "true",
        }.items(),
    )

    # ── 3. Our motion planning node (delayed 15 s) ───────────────────────────
    import yaml, os
    from ament_index_python.packages import get_package_share_directory as gpsd
    from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
    from launch_ros.substitutions import FindPackageShare

    def load_yaml(pkg, path):
        return yaml.safe_load(open(os.path.join(gpsd(pkg), path)))

    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([FindPackageShare("ur_description"), "urdf", "ur.urdf.xacro"]),
        " robot_ip:=0.0.0.0",
        " joint_limit_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", "ur5", "joint_limits.yaml"]),
        " kinematics_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", "ur5", "default_kinematics.yaml"]),
        " physical_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", "ur5", "physical_parameters.yaml"]),
        " visual_params:=",
        PathJoinSubstitution([FindPackageShare("ur_description"), "config", "ur5", "visual_parameters.yaml"]),
        " safety_limits:=true",
        " safety_pos_margin:=0.15",
        " safety_k_position:=20",
        " name:=ur",
        " use_fake_hardware:=true",
        " fake_sensor_commands:=false",
    ])

    planner_node = TimerAction(
        period=6.0,
        actions=[Node(
            package="ur5_motion_planning",
            executable="motion_planning_node",
            name="ur5_motion_planner",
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

    return LaunchDescription([ur5_control, ur_moveit, planner_node])
