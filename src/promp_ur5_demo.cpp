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
#include <visualization_msgs/msg/interactive_marker.hpp>
#include <visualization_msgs/msg/interactive_marker_control.hpp>
#include <visualization_msgs/msg/interactive_marker_feedback.hpp>
#include <interactive_markers/interactive_marker_server.hpp>

#include "promp.hpp"

#include <Eigen/Dense>
#include <fstream>
#include <random>
#include <thread>
#include <vector>
#include <cmath>
#include <mutex>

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

// ── Generate ProMP trajectory that ends at q_target ───────────────────────
// 1. Finds t_target: the step on the mean where q_target naturally fits.
// 2. Conditions each ProMP with a VIA-POINT at t_target (addViaPoint).
//    ProMP via-point conditioning is LOCALIZED: far from t_target the
//    trajectory stays on the mean, only near t_target does it bend to
//    pass through q_target.
// 3. Generates the FULL conditioned trajectory, then TRUNCATES at t_target
//    so q_target becomes the end point.
//
// Result: orange == mean everywhere except a localized bend near the red
// target, and orange ENDS exactly at q_target.
static std::vector<Eigen::VectorXd> generateToTarget(
    std::vector<ProMP>& promps,
    const std::vector<Eigen::VectorXd>& mean_traj,
    const std::vector<double>& q_target,
    const rclcpp::Logger& log,
    double std_via = 1e-6)
{
    int traj_len = static_cast<int>(mean_traj[0].size());

    // Step 1: find where q_target sits on the mean trajectory
    int t_target = 0;
    double best  = std::numeric_limits<double>::max();
    for (int t = 0; t < traj_len; ++t) {
        double dist = 0.0;
        for (int j = 0; j < N_JOINTS; ++j) {
            double d = mean_traj[j](t) - q_target[j];
            dist += d * d;
        }
        if (dist < best) { best = dist; t_target = t; }
    }

    RCLCPP_INFO(log,
        "Target at step %d / %d on mean (dist=%.4f rad) — via-point conditioning...",
        t_target, traj_len, std::sqrt(best));

    // Step 2: condition each ProMP with a localized via-point at t_target
    for (int j = 0; j < N_JOINTS; ++j) {
        promps[j].addViaPoint(static_cast<double>(t_target), q_target[j], std_via);
        promps[j].conditionViaPoints();
    }

    // Step 3: generate the FULL conditioned trajectory, then truncate at t_target
    std::vector<Eigen::VectorXd> result(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j) {
        Eigen::VectorXd full = promps[j].generateTrajectory(traj_len);
        result[j] = full.head(t_target + 1);   // orange ends at q_target
    }

    return result;
}

// ── Compute EEF Cartesian pose from joint angles via FK ───────────────────
static geometry_msgs::msg::Pose jointToCartesian(
    const std::vector<double>& q,
    const moveit::core::RobotModelConstPtr& robot_model)
{
    moveit::core::RobotState rs(robot_model);
    const auto* jmg = robot_model->getJointModelGroup(PLANNING_GROUP);
    rs.setJointGroupPositions(jmg, q);
    rs.updateLinkTransforms();
    const Eigen::Isometry3d& tf = rs.getGlobalLinkTransform(EEF_LINK);

    geometry_msgs::msg::Pose pose;
    pose.position.x = tf.translation().x();
    pose.position.y = tf.translation().y();
    pose.position.z = tf.translation().z();
    pose.orientation.w = 1.0;
    return pose;
}

// ── IK: Cartesian pose → joint angles (interactive marker only) ───────────
// Seeded with q_seed so the solution stays near the current configuration.
// Returns true and fills q_out on success; false if the pose is unreachable.
static bool cartesianToJointIK(
    const geometry_msgs::msg::Pose& pose,
    const moveit::core::RobotModelConstPtr& robot_model,
    const std::vector<double>& q_seed,
    std::vector<double>& q_out)
{
    moveit::core::RobotState rs(robot_model);
    const auto* jmg = robot_model->getJointModelGroup(PLANNING_GROUP);
    rs.setJointGroupPositions(jmg, q_seed);
    rs.updateLinkTransforms();

    if (!rs.setFromIK(jmg, pose, 0.1))
        return false;

    rs.copyJointGroupPositions(jmg, q_out);
    return true;
}

// ── Build the draggable red-sphere interactive marker ─────────────────────
static visualization_msgs::msg::InteractiveMarker makeTargetInteractiveMarker(
    const geometry_msgs::msg::Pose& pose)
{
    visualization_msgs::msg::InteractiveMarker im;
    im.header.frame_id = "base_link";
    im.name            = "target";
    im.description     = "ProMP target (drag me)";
    im.scale           = 0.2;
    im.pose            = pose;

    // Red sphere visual (always shown)
    visualization_msgs::msg::Marker sphere;
    sphere.type    = visualization_msgs::msg::Marker::SPHERE;
    sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.05;
    sphere.color.r = 1.0f;
    sphere.color.g = 0.0f;
    sphere.color.b = 0.0f;
    sphere.color.a = 1.0f;

    visualization_msgs::msg::InteractiveMarkerControl sphere_ctrl;
    sphere_ctrl.always_visible = true;
    sphere_ctrl.markers.push_back(sphere);
    sphere_ctrl.interaction_mode =
        visualization_msgs::msg::InteractiveMarkerControl::NONE;
    im.controls.push_back(sphere_ctrl);

    // Three MOVE_AXIS drag handles (X red, Y green, Z blue arrows)
    auto add_axis = [&](double qx, double qy, double qz, const std::string& name) {
        visualization_msgs::msg::InteractiveMarkerControl c;
        c.orientation.w = 0.7071068;
        c.orientation.x = qx * 0.7071068;
        c.orientation.y = qy * 0.7071068;
        c.orientation.z = qz * 0.7071068;
        c.name             = name;
        c.interaction_mode =
            visualization_msgs::msg::InteractiveMarkerControl::MOVE_AXIS;
        im.controls.push_back(c);
    };
    add_axis(1, 0, 0, "move_x");
    add_axis(0, 0, 1, "move_y");   // quaternion (0,0,1) → moves along Y
    add_axis(0, 1, 0, "move_z");   // quaternion (0,1,0) → moves along Z

    return im;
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

    // ── 4. Publish static markers (blue demos + green mean) once ──────────
    RCLCPP_INFO(logger, "==[4/6] Publishing demo + mean markers...");
    auto eef_mean = computeEEFPath(mean_traj, move_group.getRobotModel());
    publishDemoMarkers(node, demos, move_group.getRobotModel());    // blue lines
    publishTrajectoryMarker(node, eef_mean);                        // green line

    // Persistent orange publisher (latched, survives the whole session)
    auto orange_pub = node->create_publisher<visualization_msgs::msg::Marker>(
        "/promp_conditioned_trajectory", rclcpp::QoS(1).transient_local());

    auto publishOrange = [&](const std::vector<geometry_msgs::msg::Point>& path) {
        visualization_msgs::msg::Marker m;
        m.header.frame_id    = "base_link";
        m.header.stamp       = node->now();
        m.ns                 = "promp_conditioned";
        m.id                 = 0;
        m.type               = visualization_msgs::msg::Marker::LINE_STRIP;
        m.action             = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.004;
        m.color.r = 1.0f; m.color.g = 0.5f; m.color.b = 0.0f; m.color.a = 1.0f;
        m.points  = path;
        orange_pub->publish(m);
    };

    // ── 5. Interactive target: drag red sphere → regenerate + execute ─────
    // Default target (joint space) — also the marker's start position.
    std::vector<double> q_target = {
        M_PI/4, -M_PI/3, M_PI/2, -M_PI/6, -M_PI/2, 0.0
    };
    const std::vector<double> HOME = {0.0, -M_PI/2, 0.0, -M_PI/2, 0.0, 0.0};

    // Execute a trajectory: reset arm to HOME, then trace orange to target.
    auto executeTraj = [&](const std::vector<Eigen::VectorXd>& traj) {
        std::vector<double> q0(N_JOINTS);
        for (int j = 0; j < N_JOINTS; ++j) q0[j] = traj[j](0);

        move_group.setStartStateToCurrentState();
        move_group.setJointValueTarget(q0);
        moveit::planning_interface::MoveGroupInterface::Plan home_plan;
        if (move_group.plan(home_plan) ==
            moveit::planning_interface::MoveItErrorCode::SUCCESS)
            move_group.execute(home_plan);
        rclcpp::sleep_for(std::chrono::milliseconds(400));

        const int n = static_cast<int>(traj[0].size());
        moveit_msgs::msg::RobotTrajectory rt;
        rt.joint_trajectory.joint_names = JOINT_NAMES;
        for (int i = 0; i < n; ++i) {
            trajectory_msgs::msg::JointTrajectoryPoint pt;
            for (int j = 0; j < N_JOINTS; ++j)
                pt.positions.push_back(traj[j](i));
            double t_sec = i * DT;
            pt.time_from_start.sec     = static_cast<int32_t>(t_sec);
            pt.time_from_start.nanosec =
                static_cast<uint32_t>((t_sec - pt.time_from_start.sec) * 1e9);
            rt.joint_trajectory.points.push_back(pt);
        }
        moveit::planning_interface::MoveGroupInterface::Plan promp_plan;
        promp_plan.trajectory_ = rt;
        move_group.execute(promp_plan);
    };

    // Regenerate orange for a dragged Cartesian target, then execute it.
    auto regenerateAndExecute = [&](const geometry_msgs::msg::Pose& tpose) {
        std::vector<double> q_new;
        if (!cartesianToJointIK(tpose, move_group.getRobotModel(), q_target, q_new)) {
            RCLCPP_WARN(logger,
                "IK failed for dragged target (%.3f, %.3f, %.3f) — keeping previous.",
                tpose.position.x, tpose.position.y, tpose.position.z);
            return;
        }
        q_target = q_new;

        std::vector<ProMP> cp = promps;
        auto traj = generateToTarget(cp, mean_traj, q_new, logger);
        auto eef  = computeEEFPath(traj, move_group.getRobotModel());

        publishOrange(eef);
        saveEEFPathToCSV(eef, "/tmp/promp_eef_trajectory.csv", logger);
        RCLCPP_INFO(logger, "Orange regenerated for new target — executing...");
        executeTraj(traj);
    };

    // Initial orange (default target)
    {
        std::vector<ProMP> cp = promps;
        auto traj = generateToTarget(cp, mean_traj, q_target, logger);
        publishOrange(computeEEFPath(traj, move_group.getRobotModel()));
    }

    // Interactive marker server + draggable red sphere
    interactive_markers::InteractiveMarkerServer server("promp_target_marker", node);

    geometry_msgs::msg::Pose latest_pose;
    bool   drag_pending = false;
    std::chrono::steady_clock::time_point last_update;
    std::mutex mtx;

    auto init_pose = jointToCartesian(q_target, move_group.getRobotModel());
    auto im = makeTargetInteractiveMarker(init_pose);

    // RViz sends POSE_UPDATE (1) during drag and MOUSE_DOWN (4), but NOT
    // MOUSE_UP for MOVE_AXIS controls. So we register the DEFAULT callback
    // (all events) and store the latest pose on every POSE_UPDATE / MOUSE_UP.
    server.insert(im,
        [&](visualization_msgs::msg::InteractiveMarkerFeedback::ConstSharedPtr fb) {
            using FB = visualization_msgs::msg::InteractiveMarkerFeedback;
            if (fb->event_type == FB::POSE_UPDATE || fb->event_type == FB::MOUSE_UP) {
                std::lock_guard<std::mutex> lk(mtx);
                latest_pose  = fb->pose;
                last_update  = std::chrono::steady_clock::now();
                drag_pending = true;
            }
        });
    server.applyChanges();

    RCLCPP_INFO(logger,
        "==[5/6] Ready. Drag the RED SPHERE in RViz, then release and wait.");

    // ── 6. Debounced interactive loop ─────────────────────────────────────
    // Trigger regeneration once the drag SETTLES (no new pose for 600 ms),
    // so a single drag produces a single regenerate+execute.
    while (rclcpp::ok()) {
        geometry_msgs::msg::Pose p;
        bool go = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (drag_pending) {
                auto idle = std::chrono::steady_clock::now() - last_update;
                if (idle > std::chrono::milliseconds(600)) {
                    p = latest_pose;
                    drag_pending = false;
                    go = true;
                }
            }
        }
        if (go) regenerateAndExecute(p);
        rclcpp::sleep_for(std::chrono::milliseconds(100));
    }

    rclcpp::shutdown();
    spin_thread.join();
    return 0;
}
