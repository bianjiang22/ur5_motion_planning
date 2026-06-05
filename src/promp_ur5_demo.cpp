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
#include <visualization_msgs/msg/marker_array.hpp>

#include "promp.hpp"

#include <Eigen/Dense>
#include <fstream>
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

// ── Condition all ProMPs on a new Cartesian target ────────────────────────
// Seeds the IK solver with the LAST joint config of the mean trajectory so
// IK always finds the solution closest to what the demos already learned,
// preventing the solver jumping to a completely different arm configuration
// when the target shifts by a small amount.
// std_goal: 1e-6 = hard constraint (EEF stops exactly at target).
//           IK seeding makes this stable even for small target shifts.
static bool conditionOnTarget(
    std::vector<ProMP>& promps,
    const geometry_msgs::msg::Pose& target_pose,
    const moveit::core::RobotModelConstPtr& robot_model,
    const rclcpp::Logger& log,
    double std_goal = 1e-6)
{
    moveit::core::RobotState rs(robot_model);
    const auto* jmg = robot_model->getJointModelGroup(PLANNING_GROUP);

    // Seed IK with the last point of the mean trajectory so the solver
    // stays in the same joint-space region as the learned demos.
    std::vector<double> q_seed(promps.size());
    for (size_t j = 0; j < promps.size(); ++j) {
        auto traj = promps[j].generateTrajectory(1.0);
        q_seed[j] = traj(traj.size() - 1);
    }
    rs.setJointGroupPositions(jmg, q_seed);
    rs.updateLinkTransforms();

    // IK is seeded near the mean trajectory end — stays in same configuration
    if (!rs.setFromIK(jmg, target_pose, 0.1)) {
        RCLCPP_ERROR(log,
            "conditionOnTarget: IK failed for (%.3f, %.3f, %.3f) — target skipped.",
            target_pose.position.x,
            target_pose.position.y,
            target_pose.position.z);
        return false;
    }

    std::vector<double> q_target;
    rs.copyJointGroupPositions(jmg, q_target);

    RCLCPP_INFO(log,
        "Target (%.3f, %.3f, %.3f) → joints [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
        target_pose.position.x, target_pose.position.y, target_pose.position.z,
        q_target[0], q_target[1], q_target[2],
        q_target[3], q_target[4], q_target[5]);

    for (int j = 0; j < static_cast<int>(promps.size()); ++j) {
        promps[j].setGoal(q_target[j], std_goal);
        promps[j].conditionViaPoints();
    }

    RCLCPP_INFO(log, "ProMPs conditioned on new target (std=%.0e).", std_goal);
    return true;
}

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

static Eigen::MatrixXd generateDemo(
    std::mt19937& rng,
    const std::vector<std::vector<double>>& keyframes)
{
    std::normal_distribution<double> noise(0.0, NOISE_STD);
    Eigen::MatrixXd demo(N_JOINTS, TRAJ_LEN);
    const int n_segs  = static_cast<int>(keyframes.size()) - 1;
    const int seg_len = TRAJ_LEN / n_segs;
    for (int s = 0; s < n_segs; ++s) {
        for (int k = 0; k < seg_len; ++k) {
            double t = static_cast<double>(k) / std::max(seg_len - 1, 1);
            auto q = smoothStep(keyframes[s], keyframes[s + 1], t);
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

// ── Compute EEF Cartesian path via FK ─────────────────────────────────────
// Returns a vector of (x, y, z) points — one per trajectory step.
static std::vector<geometry_msgs::msg::Point> computeEEFPath(
    const std::vector<Eigen::VectorXd>& joint_traj,
    const moveit::core::RobotModelConstPtr& robot_model)
{
    moveit::core::RobotState rs(robot_model);
    const auto* jmg = robot_model->getJointModelGroup(PLANNING_GROUP);

    std::vector<geometry_msgs::msg::Point> path;
    int steps = static_cast<int>(joint_traj[0].size());
    path.reserve(steps);

    for (int i = 0; i < steps; ++i) {
        std::vector<double> q(N_JOINTS);
        for (int j = 0; j < N_JOINTS; ++j)
            q[j] = joint_traj[j](i);

        rs.setJointGroupPositions(jmg, q);
        rs.updateLinkTransforms();

        const Eigen::Isometry3d& tf = rs.getGlobalLinkTransform(EEF_LINK);
        geometry_msgs::msg::Point pt;
        pt.x = tf.translation().x();
        pt.y = tf.translation().y();
        pt.z = tf.translation().z();
        path.push_back(pt);
    }
    return path;
}

// ── Save EEF path to CSV ──────────────────────────────────────────────────
static void saveEEFPathToCSV(const std::vector<geometry_msgs::msg::Point>& path,
                              const std::string& filepath,
                              const rclcpp::Logger& log)
{
    std::ofstream f(filepath);
    f << "step,x,y,z\n";
    for (int i = 0; i < static_cast<int>(path.size()); ++i)
        f << i << "," << path[i].x << "," << path[i].y << "," << path[i].z << "\n";
    f.close();
    RCLCPP_INFO(log, "EEF trajectory saved → %s  (%zu points)", filepath.c_str(), path.size());
}

// ── Publish green LINE_STRIP marker for the mean EEF trajectory ───────────
static void publishTrajectoryMarker(
    rclcpp::Node::SharedPtr node,
    const std::vector<geometry_msgs::msg::Point>& eef_path)
{
    auto pub = node->create_publisher<visualization_msgs::msg::Marker>(
        "/promp_mean_trajectory", rclcpp::QoS(1).transient_local());

    visualization_msgs::msg::Marker marker;
    marker.header.frame_id    = "base_link";
    marker.header.stamp       = node->now();
    marker.ns                 = "promp";
    marker.id                 = 0;
    marker.type               = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action             = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;

    // Green, 4 mm thick
    marker.scale.x = 0.004;
    marker.color.r = 0.0f;
    marker.color.g = 1.0f;
    marker.color.b = 0.0f;
    marker.color.a = 1.0f;
    marker.points  = eef_path;

    for (int i = 0; i < 5; ++i) {
        pub->publish(marker);
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }

    RCLCPP_INFO(node->get_logger(),
        "Red mean marker published  (%zu points)  on /promp_mean_trajectory",
        eef_path.size());
}

// ── Publish orange LINE_STRIP for the conditioned (new) trajectory ────────
static void publishConditionedMarker(
    rclcpp::Node::SharedPtr node,
    const std::vector<geometry_msgs::msg::Point>& eef_path)
{
    auto pub = node->create_publisher<visualization_msgs::msg::Marker>(
        "/promp_conditioned_trajectory", rclcpp::QoS(1).transient_local());

    visualization_msgs::msg::Marker marker;
    marker.header.frame_id    = "base_link";
    marker.header.stamp       = node->now();
    marker.ns                 = "promp_conditioned";
    marker.id                 = 0;
    marker.type               = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action             = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;

    // Orange, 4 mm thick
    marker.scale.x = 0.004;
    marker.color.r = 1.0f;
    marker.color.g = 0.5f;
    marker.color.b = 0.0f;
    marker.color.a = 1.0f;
    marker.points  = eef_path;

    for (int i = 0; i < 5; ++i) {
        pub->publish(marker);
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }

    RCLCPP_INFO(node->get_logger(),
        "Orange conditioned trajectory published  (%zu points)  on /promp_conditioned_trajectory",
        eef_path.size());
}

// ── Publish red SPHERE marker at the target Cartesian coordinate ──────────
static void publishTargetMarker(
    rclcpp::Node::SharedPtr node,
    const geometry_msgs::msg::Pose& target_pose)
{
    auto pub = node->create_publisher<visualization_msgs::msg::Marker>(
        "/promp_target", rclcpp::QoS(1).transient_local());

    visualization_msgs::msg::Marker marker;
    marker.header.frame_id    = "base_link";
    marker.header.stamp       = node->now();
    marker.ns                 = "promp_target";
    marker.id                 = 0;
    marker.type               = visualization_msgs::msg::Marker::SPHERE;
    marker.action             = visualization_msgs::msg::Marker::ADD;
    marker.pose               = target_pose;

    // Red sphere, 5 cm diameter
    marker.scale.x = 0.05;
    marker.scale.y = 0.05;
    marker.scale.z = 0.05;
    marker.color.r = 1.0f;
    marker.color.g = 0.0f;
    marker.color.b = 0.0f;
    marker.color.a = 1.0f;

    for (int i = 0; i < 5; ++i) {
        pub->publish(marker);
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }

    RCLCPP_INFO(node->get_logger(),
        "Red target marker published at (%.3f, %.3f, %.3f)",
        target_pose.position.x,
        target_pose.position.y,
        target_pose.position.z);
}

// ── Publish blue LINE_STRIP markers for every demo trajectory ─────────────
static void publishDemoMarkers(
    rclcpp::Node::SharedPtr node,
    const std::vector<Eigen::MatrixXd>& demos,   // demos[d](joint, step)
    const moveit::core::RobotModelConstPtr& robot_model)
{
    auto pub = node->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/promp_demo_trajectories", rclcpp::QoS(1).transient_local());

    moveit::core::RobotState rs(robot_model);
    const auto* jmg = robot_model->getJointModelGroup(PLANNING_GROUP);

    visualization_msgs::msg::MarkerArray array;

    for (int d = 0; d < static_cast<int>(demos.size()); ++d) {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id    = "base_link";
        marker.header.stamp       = node->now();
        marker.ns                 = "promp_demos";
        marker.id                 = d;
        marker.type               = visualization_msgs::msg::Marker::LINE_STRIP;
        marker.action             = visualization_msgs::msg::Marker::ADD;
        marker.pose.orientation.w = 1.0;

        // Blue, 2 mm thick (thinner than the green mean line)
        marker.scale.x  = 0.002;
        marker.color.r  = 0.0f;
        marker.color.g  = 0.4f;
        marker.color.b  = 1.0f;
        marker.color.a  = 0.6f;   // slightly transparent so mean stands out

        int steps = static_cast<int>(demos[d].cols());
        for (int i = 0; i < steps; ++i) {
            std::vector<double> q(N_JOINTS);
            for (int j = 0; j < N_JOINTS; ++j)
                q[j] = demos[d](j, i);

            rs.setJointGroupPositions(jmg, q);
            rs.updateLinkTransforms();

            const Eigen::Isometry3d& tf = rs.getGlobalLinkTransform(EEF_LINK);
            geometry_msgs::msg::Point pt;
            pt.x = tf.translation().x();
            pt.y = tf.translation().y();
            pt.z = tf.translation().z();
            marker.points.push_back(pt);
        }
        array.markers.push_back(marker);
    }

    for (int i = 0; i < 5; ++i) {
        pub->publish(array);
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }

    RCLCPP_INFO(node->get_logger(),
        "Green demo markers published  (%zu demos)  on /promp_demo_trajectories",
        demos.size());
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

    rclcpp::sleep_for(std::chrono::milliseconds(500));
    addBox(psi, logger);
    rclcpp::sleep_for(std::chrono::milliseconds(300));

    // ── 0. Define keyframes directly in joint space ───────────────────────
    //    No IK here — joint angles are specified explicitly.
    //    ↓↓ EDIT THESE JOINT ANGLES TO CHANGE THE MOTION ↓↓
    //         [pan,     lift,    elbow,   w1,      w2,      w3]  (radians)
    const std::vector<std::vector<double>> keyframes = KEYFRAMES;
    //    ↑↑ or replace KEYFRAMES with your own vector of joint configs  ↑↑

    RCLCPP_INFO(logger, "==[0/6] Keyframes loaded (%zu configs, joint space).",
                keyframes.size());

    // ── 1. Generate synthetic demonstrations ──────────────────────────────
    RCLCPP_INFO(logger,
        "==[1/6] Generating %d synthetic demos (%d joints, %d steps each)...",
        N_DEMOS, N_JOINTS, TRAJ_LEN);
    std::mt19937 rng(std::random_device{}());   // non-deterministic seed
    std::vector<Eigen::MatrixXd> demos;
    for (int d = 0; d < N_DEMOS; ++d)
        demos.push_back(generateDemo(rng, keyframes));

    // ── 2. Train one ProMP per joint ───────────────────────────────────────
    RCLCPP_INFO(logger, "==[2/6] Training %d ProMPs (%d RBFs each)...",
                N_JOINTS, N_RBF);
    std::vector<ProMP> promps;
    const double std_bf = 1.0 / std::sqrt(static_cast<double>(N_RBF * N_RBF));
    for (int j = 0; j < N_JOINTS; ++j) {
        Eigen::MatrixXd data(N_DEMOS, TRAJ_LEN);
        for (int d = 0; d < N_DEMOS; ++d)
            data.row(d) = demos[d].row(j);
        promps.emplace_back(data, N_RBF, std_bf);
    }

    // ── 3. Generate mean trajectory from all demos ────────────────────────
    // generateTrajectory(1.0) returns Φ·μ_w — the pure mean learned from
    // all 10 demos. Target coordinate is NOT involved here.
    RCLCPP_INFO(logger, "==[3/6] Generating mean trajectory from all demos...");

    std::vector<Eigen::VectorXd> mean_traj(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j)
        mean_traj[j] = promps[j].generateTrajectory(1.0);

    const int steps = static_cast<int>(mean_traj[0].size());
    RCLCPP_INFO(logger, "   %d steps  dt=%.2fs  total=%.1fs",
                steps, DT, steps * DT);

    // ── 3.5 Condition on target → generate new trajectory (orange) ──────────
    // ↓↓ EDIT THIS POSE to change the target ↓↓
    geometry_msgs::msg::Pose target_pose;
    target_pose.orientation.w = 1.0;
    target_pose.position.x =  0.40;
    target_pose.position.y = -0.38;
    target_pose.position.z =  0.45;
    // ↑↑ ──────────────────────────────────── ↑↑

    // Work on a copy of promps so the green mean is untouched
    std::vector<ProMP> conditioned_promps = promps;
    if (!conditionOnTarget(conditioned_promps, target_pose,
                           move_group.getRobotModel(), logger)) {
        RCLCPP_ERROR(logger, "IK cancelled — target pose unreachable. Shutting down.");
        rclcpp::shutdown(); spin_thread.join(); return 1;
    }

    std::vector<Eigen::VectorXd> cond_traj(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j)
        cond_traj[j] = conditioned_promps[j].generateTrajectory(1.0);

    RCLCPP_INFO(logger, "   New trajectory conditioned on target generated.");

    // ── 4. Publish markers + save CSV ─────────────────────────────────────
    RCLCPP_INFO(logger, "==[4/6] Publishing markers, saving CSV...");

    auto eef_mean = computeEEFPath(mean_traj, move_group.getRobotModel());
    auto eef_cond = computeEEFPath(cond_traj,  move_group.getRobotModel());

    saveEEFPathToCSV(eef_cond, "/tmp/promp_eef_trajectory.csv", logger);

    publishTargetMarker(node, target_pose);                         // red sphere:  target
    publishDemoMarkers(node, demos, move_group.getRobotModel());    // blue lines:  demos
    publishTrajectoryMarker(node, eef_mean);                        // green line:  mean from demos
    publishConditionedMarker(node, eef_cond);                       // orange line: new trajectory

    // ── 5. Execute the new conditioned trajectory on UR5 ─────────────────
    RCLCPP_INFO(logger, "==[5/6] Executing conditioned trajectory on UR5...");

    std::vector<double> q_start(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j)
        q_start[j] = cond_traj[j](0);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    move_group.setStartStateToCurrentState();
    move_group.setJointValueTarget(q_start);
    if (move_group.plan(plan) ==
        moveit::planning_interface::MoveItErrorCode::SUCCESS) {
        RCLCPP_INFO(logger, "   Moving to trajectory start...");
        move_group.execute(plan);
    }
    rclcpp::sleep_for(std::chrono::milliseconds(500));

    // Build and execute RobotTrajectory
    moveit_msgs::msg::RobotTrajectory robot_traj;
    robot_traj.joint_trajectory.joint_names = JOINT_NAMES;
    for (int i = 0; i < steps; ++i) {
        trajectory_msgs::msg::JointTrajectoryPoint pt;
        for (int j = 0; j < N_JOINTS; ++j)
            pt.positions.push_back(cond_traj[j](i));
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
