/**
 * promp_ur5_demo.cpp
 *
 * Demonstrates ProMP (Probabilistic Movement Primitives) integrated with UR5:
 *  1. Generates N_DEMOS synthetic joint-space demonstrations of the box-crossing motion
 *  2. Trains one ProMP per UR5 joint (6 total)
 *  3. Generates the mean ProMP trajectory
 *  4. Publishes the mean EEF path as a RED LINE in RViz  ← new
 *  5. Adds a box obstacle to the MoveIt planning scene
 *  6. Executes the ProMP-generated trajectory on the UR5 via MoveIt
 */

#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include "promp.hpp"

#include <Eigen/Dense>
#include <random>
#include <thread>
#include <vector>
#include <cmath>

// ── Constants ──────────────────────────────────────────────────────────────
static const std::string PLANNING_GROUP = "ur_manipulator";
static const std::string EEF_LINK       = "tool0";

static const int    N_JOINTS  = 6;
static const int    N_DEMOS   = 10;
static const int    TRAJ_LEN  = 100;
static const int    N_RBF     = 15;
static const double NOISE_STD = 0.03;
static const double DT        = 0.08;

static const std::vector<std::string> JOINT_NAMES = {
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint",      "wrist_2_joint",       "wrist_3_joint"
};

//                              pan       lift      elbow     w1        w2       w3
static const std::vector<std::vector<double>> KEYFRAMES = {
    { 0.00,  -M_PI/2,  0.00,  -M_PI/2,  0.00,   0.0},   // home
    {-M_PI/4,-M_PI/3,  M_PI/2,-M_PI/6, -M_PI/2, 0.0},   // left of box
    { 0.00,  -M_PI/4,  M_PI/2,-M_PI/4, -M_PI/2, 0.0},   // above box centre
    { M_PI/4,-M_PI/3,  M_PI/2,-M_PI/6, -M_PI/2, 0.0},   // right of box
    { 0.00,  -M_PI/2,  0.00,  -M_PI/2,  0.00,   0.0},   // home
};

// ── Helpers ────────────────────────────────────────────────────────────────

static std::vector<double> smoothStep(const std::vector<double>& a,
                                      const std::vector<double>& b, double t)
{
    double s = t * t * (3.0 - 2.0 * t);
    std::vector<double> q(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j)
        q[j] = a[j] + s * (b[j] - a[j]);
    return q;
}

static Eigen::MatrixXd generateDemo(std::mt19937& rng)
{
    std::normal_distribution<double> noise(0.0, NOISE_STD);
    Eigen::MatrixXd demo(N_JOINTS, TRAJ_LEN);
    const int n_segs  = static_cast<int>(KEYFRAMES.size()) - 1;
    const int seg_len = TRAJ_LEN / n_segs;
    for (int s = 0; s < n_segs; ++s) {
        for (int k = 0; k < seg_len; ++k) {
            double t = static_cast<double>(k) / std::max(seg_len - 1, 1);
            auto q = smoothStep(KEYFRAMES[s], KEYFRAMES[s + 1], t);
            int col = s * seg_len + k;
            for (int j = 0; j < N_JOINTS; ++j)
                demo(j, col) = q[j] + noise(rng);
        }
    }
    return demo;
}

static void addBox(moveit::planning_interface::PlanningSceneInterface& psi,
                   const rclcpp::Logger& log)
{
    moveit_msgs::msg::CollisionObject box;
    box.header.frame_id = "base_link";
    box.id              = "obstacle_box";
    box.operation       = moveit_msgs::msg::CollisionObject::ADD;

    shape_msgs::msg::SolidPrimitive shape;
    shape.type       = shape_msgs::msg::SolidPrimitive::BOX;
    shape.dimensions = {0.12, 0.12, 0.25};

    geometry_msgs::msg::Pose pose;
    pose.orientation.w = 1.0;
    pose.position.x    = 0.40;
    pose.position.y    = 0.00;
    pose.position.z    = 0.125;

    box.primitives.push_back(shape);
    box.primitive_poses.push_back(pose);
    psi.applyCollisionObject(box);
    RCLCPP_INFO(log, "Box obstacle added  (top = z=0.25 m)");
}

// ── Publish red LINE_STRIP marker for the mean EEF trajectory ─────────────
static void publishTrajectoryMarker(
    rclcpp::Node::SharedPtr node,
    const std::vector<Eigen::VectorXd>& mean_traj,
    const moveit::core::RobotModelConstPtr& robot_model)
{
    auto pub = node->create_publisher<visualization_msgs::msg::Marker>(
        "/promp_mean_trajectory", rclcpp::QoS(1).transient_local());

    // Compute FK for every trajectory step
    moveit::core::RobotState rs(robot_model);
    const auto* jmg = robot_model->getJointModelGroup(PLANNING_GROUP);

    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = "base_link";
    marker.header.stamp    = node->now();
    marker.ns              = "promp";
    marker.id              = 0;
    marker.type            = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action          = visualization_msgs::msg::Marker::ADD;

    // Red, 4 mm thick
    marker.scale.x    = 0.004;
    marker.color.r    = 1.0f;
    marker.color.g    = 0.0f;
    marker.color.b    = 0.0f;
    marker.color.a    = 1.0f;
    marker.pose.orientation.w = 1.0;

    int steps = static_cast<int>(mean_traj[0].size());
    for (int i = 0; i < steps; ++i) {
        std::vector<double> q(N_JOINTS);
        for (int j = 0; j < N_JOINTS; ++j)
            q[j] = mean_traj[j](i);

        rs.setJointGroupPositions(jmg, q);
        rs.updateLinkTransforms();

        const Eigen::Isometry3d& tf = rs.getGlobalLinkTransform(EEF_LINK);

        geometry_msgs::msg::Point pt;
        pt.x = tf.translation().x();
        pt.y = tf.translation().y();
        pt.z = tf.translation().z();
        marker.points.push_back(pt);
    }

    // Publish a few times so RViz is sure to receive it
    for (int i = 0; i < 5; ++i) {
        pub->publish(marker);
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }

    RCLCPP_INFO(node->get_logger(),
        "Red trajectory marker published  (%d points)  on /promp_mean_trajectory",
        steps);
}

// ── Main ───────────────────────────────────────────────────────────────────
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);
    auto node = rclcpp::Node::make_shared("promp_ur5_demo", options);

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    std::thread spin_thread([&executor]() { executor.spin(); });

    auto logger = node->get_logger();

    moveit::planning_interface::MoveGroupInterface move_group(node, PLANNING_GROUP);
    moveit::planning_interface::PlanningSceneInterface psi;

    move_group.setMaxVelocityScalingFactor(0.2);
    move_group.setMaxAccelerationScalingFactor(0.2);
    move_group.setPlanningTime(10.0);

    rclcpp::sleep_for(std::chrono::seconds(2));
    addBox(psi, logger);
    rclcpp::sleep_for(std::chrono::seconds(1));

    // ── 1. Generate synthetic demonstrations ──────────────────────────────
    RCLCPP_INFO(logger,
        "==[1/5] Generating %d synthetic demos (%d joints, %d steps each)...",
        N_DEMOS, N_JOINTS, TRAJ_LEN);
    std::mt19937 rng(42);
    std::vector<Eigen::MatrixXd> demos;
    for (int d = 0; d < N_DEMOS; ++d)
        demos.push_back(generateDemo(rng));

    // ── 2. Train one ProMP per joint ───────────────────────────────────────
    RCLCPP_INFO(logger, "==[2/5] Training %d ProMPs (%d RBFs each)...",
                N_JOINTS, N_RBF);
    std::vector<ProMP> promps;
    const double std_bf = 1.0 / std::sqrt(static_cast<double>(N_RBF * N_RBF));
    for (int j = 0; j < N_JOINTS; ++j) {
        Eigen::MatrixXd data(N_DEMOS, TRAJ_LEN);
        for (int d = 0; d < N_DEMOS; ++d)
            data.row(d) = demos[d].row(j);
        promps.emplace_back(data, N_RBF, std_bf);
    }

    // ── 3. Generate mean ProMP trajectory ─────────────────────────────────
    RCLCPP_INFO(logger, "==[3/5] Generating mean ProMP trajectory...");
    std::vector<Eigen::VectorXd> mean_traj(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j)
        mean_traj[j] = promps[j].generateTrajectory(1.0);

    const int steps = static_cast<int>(mean_traj[0].size());
    RCLCPP_INFO(logger, "   %d steps  dt=%.2fs  total=%.1fs",
                steps, DT, steps * DT);

    // ── 4. Publish red trajectory marker in RViz ───────────────────────────
    RCLCPP_INFO(logger, "==[4/5] Publishing red EEF trajectory marker...");
    publishTrajectoryMarker(node, mean_traj, move_group.getRobotModel());

    // ── 5. Execute ProMP trajectory on UR5 ────────────────────────────────
    RCLCPP_INFO(logger, "==[5/5] Executing ProMP trajectory on UR5...");

    // Move to trajectory start
    std::vector<double> q_start(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j)
        q_start[j] = mean_traj[j](0);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    move_group.setStartStateToCurrentState();
    move_group.setJointValueTarget(q_start);
    if (move_group.plan(plan) ==
        moveit::planning_interface::MoveItErrorCode::SUCCESS) {
        RCLCPP_INFO(logger, "   Moving to trajectory start...");
        move_group.execute(plan);
    }
    rclcpp::sleep_for(std::chrono::seconds(2));

    // Build and execute RobotTrajectory
    moveit_msgs::msg::RobotTrajectory robot_traj;
    robot_traj.joint_trajectory.joint_names = JOINT_NAMES;
    for (int i = 0; i < steps; ++i) {
        trajectory_msgs::msg::JointTrajectoryPoint pt;
        for (int j = 0; j < N_JOINTS; ++j)
            pt.positions.push_back(mean_traj[j](i));
        double t_sec = i * DT;
        pt.time_from_start.sec    = static_cast<int32_t>(t_sec);
        pt.time_from_start.nanosec =
            static_cast<uint32_t>((t_sec - pt.time_from_start.sec) * 1e9);
        robot_traj.joint_trajectory.points.push_back(pt);
    }

    moveit::planning_interface::MoveGroupInterface::Plan promp_plan;
    promp_plan.trajectory_ = robot_traj;
    auto result = move_group.execute(promp_plan);

    if (result == moveit::planning_interface::MoveItErrorCode::SUCCESS)
        RCLCPP_INFO(logger, "ProMP trajectory executed successfully.");
    else
        RCLCPP_WARN(logger, "Execution returned code %d.", result.val);

    RCLCPP_INFO(logger, "Demo complete.");

    rclcpp::shutdown();
    spin_thread.join();
    return 0;
}
