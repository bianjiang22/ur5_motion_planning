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
#include <sstream>
#include <iomanip>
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
static const int    N_RBF     = 15;   // basis functions for the ProMP MEAN
                                      // (target adaptation now uses an explicit
                                      // localized blend, not via-point conditioning)
static const double NOISE_STD = 0.03;
static const double DT        = 0.08;

// Target-adaptation mode for generateToTarget():
//   true  → masked ProMP kernel  G = M + [k(t)·m(t)]·offset  (statistical shape, masked local)
//   false → explicit smoothstep window  G = M + w(t)·offset  (hand-designed bump)
static const bool   USE_MASKED_KERNEL = true;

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

// ── Logging helpers ───────────────────────────────────────────────────────
// Format an Eigen matrix into a readable multi-line string.
static std::string matToStr(const Eigen::MatrixXd& M, int prec = 4)
{
    Eigen::IOFormat fmt(prec, 0, ", ", "\n              ", "[", "]");
    std::stringstream ss;
    ss << M.format(fmt);
    return ss.str();
}

// Log the weight mean mu_w and covariance Sigma_w for every joint's ProMP.
// 'stage' labels the moment (e.g. "TRAINING" or "AFTER VIA-POINT").
static void logCovariances(std::vector<ProMP>& promps,
                           const std::string& stage,
                           const rclcpp::Logger& log)
{
    for (int j = 0; j < N_JOINTS; ++j) {
        Eigen::VectorXd mu  = promps[j].getWeights();
        Eigen::MatrixXd cov = promps[j].getCovariance();
        RCLCPP_INFO(log,
            "[%s] joint %d  mu_w (%ld) :\n%s",
            stage.c_str(), j, static_cast<long>(mu.size()),
            matToStr(mu.transpose()).c_str());
        RCLCPP_INFO(log,
            "[%s] joint %d  Sigma_w (%ldx%ld)  trace=%.4e :\n%s",
            stage.c_str(), j,
            static_cast<long>(cov.rows()), static_cast<long>(cov.cols()),
            cov.trace(),
            matToStr(cov).c_str());
    }
}

// ── Generate trajectory that ends at q_target ─────────────────────────────
// 1. t_target = mean step whose END-EFFECTOR is closest (3D) to the target.
// 2. G_j(t) = M_j(t) + factor_j(t) * (q_target_j - M_j(t_target)) ,  t<=t_target
//    where factor_j(t) is, depending on USE_MASKED_KERNEL:
//      • masked ProMP kernel :  K_j(t)·m(t)
//          K_j(t) = ProMP influence kernel  Φᵀ Σ_w ψ*/(σ_v²+ψ*ᵀΣ_w ψ*),
//                   normalized so K_j(t_target)=1  (carries the statistical shape)
//          m(t)   = smooth mask: 0 before (t_target−WINDOW), smoothstep→1 at t_target
//                   (forces the front onto the mean and kills the kernel's tail)
//      • explicit window     :  w(t) = smoothstep bump (hand-designed)
//    Both guarantee front==mean, a localized arc, and the end lands on q_target.
static std::vector<Eigen::VectorXd> generateToTarget(
    std::vector<ProMP>& promps,                              // for the ProMP kernel
    const std::vector<Eigen::VectorXd>& mean_traj,
    const std::vector<geometry_msgs::msg::Point>& eef_mean,  // mean EEF path
    const geometry_msgs::msg::Point& target_pos,             // target in 3D
    const std::vector<double>& q_target,
    const rclcpp::Logger& log,
    int window_steps = 10)                                   // arc/mask width (steps before target)
{
    int traj_len = static_cast<int>(mean_traj[0].size());

    // Step 1: closest mean step by END-EFFECTOR Cartesian position
    int t_target = 0;
    double best  = std::numeric_limits<double>::max();
    for (int t = 0; t < traj_len; ++t) {
        double dx = eef_mean[t].x - target_pos.x;
        double dy = eef_mean[t].y - target_pos.y;
        double dz = eef_mean[t].z - target_pos.z;
        double dist = dx*dx + dy*dy + dz*dz;
        if (dist < best) { best = dist; t_target = t; }
    }

    const int t_start = std::max(0, t_target - window_steps);
    const int denom   = std::max(1, t_target - t_start);

    RCLCPP_INFO(log,
        "Target at step %d / %d (EEF dist=%.4f m) — %s over steps [%d..%d]...",
        t_target, traj_len, std::sqrt(best),
        USE_MASKED_KERNEL ? "masked ProMP kernel" : "smoothstep window",
        t_start, t_target);

    // smooth mask m(t): 0 before t_start, smoothstep up to 1 at t_target
    auto mask = [&](int t) -> double {
        if (t <= t_start)  return 0.0;
        if (t >= t_target) return 1.0;
        double u = static_cast<double>(t - t_start) / denom;
        return u * u * (3.0 - 2.0 * u);
    };

    // Step 2: per-joint blend
    std::vector<Eigen::VectorXd> result(N_JOINTS);
    for (int j = 0; j < N_JOINTS; ++j) {
        result[j] = Eigen::VectorXd(t_target + 1);
        const double offset = q_target[j] - mean_traj[j](t_target);

        // Precompute the normalized ProMP kernel K_j(t) if in kernel mode.
        Eigen::VectorXd kfac;
        if (USE_MASKED_KERNEL) {
            Eigen::MatrixXd phi = promps[j].getBasisFunction();   // N x T
            Eigen::MatrixXd Sw  = promps[j].getCovariance();      // N x N
            Eigen::VectorXd psi = phi.col(t_target);              // N
            Eigen::VectorXd Swpsi = Sw * psi;                     // N
            double den   = 1e-8 + psi.dot(Swpsi);                 // σ_v² + ψ*ᵀΣ_wψ*
            Eigen::VectorXd kvec = (phi.transpose() * Swpsi) / den;   // T  (k(t))
            double kstar = kvec(t_target);
            if (std::abs(kstar) < 1e-9) kstar = 1.0;
            kfac = kvec / kstar;                                  // K(t_target)=1
        }

        for (int t = 0; t <= t_target; ++t) {
            if (t == t_target) { result[j](t) = q_target[j]; continue; }  // exact target
            double factor = USE_MASKED_KERNEL ? (kfac(t) * mask(t)) : mask(t);
            result[j](t) = mean_traj[j](t) + factor * offset;
        }
    }

    // LOG (RED): per-joint angle difference between the regenerated (G) and
    // mean (M) trajectories, max over the overlapping steps [0 .. t_target].
    {
        std::stringstream ss;
        ss << "\033[1;31m[G - M] max joint deviation over " << (t_target + 1)
           << " steps:  ";
        for (int j = 0; j < N_JOINTS; ++j) {
            double maxd = 0.0;
            for (int t = 0; t <= t_target; ++t)
                maxd = std::max(maxd, std::abs(result[j](t) - mean_traj[j](t)));
            ss << "j" << j << "="
               << std::fixed << std::setprecision(3) << maxd << "rad/"
               << std::setprecision(1) << (maxd * 180.0 / M_PI) << "deg  ";
        }
        ss << "\033[0m";
        RCLCPP_INFO(log, "%s", ss.str().c_str());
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

// ── FK pose WITH real end-effector orientation (for IK orientation fix) ───
static geometry_msgs::msg::Pose jointToPoseFull(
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
    Eigen::Quaterniond qq(tf.rotation());
    pose.orientation.x = qq.x();
    pose.orientation.y = qq.y();
    pose.orientation.z = qq.z();
    pose.orientation.w = qq.w();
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
    im.description     = "";   // no floating text label on screen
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

    RCLCPP_INFO(logger,
        "==[0/6] Keyframes loaded: number of keyframes = %zu  (=> %zu segments, joint space).",
        keyframes.size(),
        keyframes.size() > 0 ? keyframes.size() - 1 : 0);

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

    // LOG: weight covariance Sigma_w right after training (before any via-point)
    logCovariances(promps, "TRAINING", logger);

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
        // ── Orientation fix ──────────────────────────────────────────────
        // The marker is world-aligned (identity orientation), but the mean
        // trajectory's wrist is NOT at identity. Solving IK with identity
        // orientation returns a joint config far from the mean even for a
        // point ON the mean. So we: (1) find the nearest mean step by
        // POSITION, (2) take the mean's orientation there, (3) solve IK with
        // (dragged position, mean orientation), seeded at the mean config.
        // → a target on the mean yields the mean's joint config (orange=mean).
        int t_near = 0;
        double best = std::numeric_limits<double>::max();
        for (int t = 0; t < static_cast<int>(eef_mean.size()); ++t) {
            double dx = eef_mean[t].x - tpose.position.x;
            double dy = eef_mean[t].y - tpose.position.y;
            double dz = eef_mean[t].z - tpose.position.z;
            double d  = dx*dx + dy*dy + dz*dz;
            if (d < best) { best = d; t_near = t; }
        }
        std::vector<double> q_mean(N_JOINTS);
        for (int j = 0; j < N_JOINTS; ++j) q_mean[j] = mean_traj[j](t_near);

        geometry_msgs::msg::Pose ik_pose;
        ik_pose.position    = tpose.position;                                  // dragged position
        ik_pose.orientation = jointToPoseFull(q_mean, move_group.getRobotModel()).orientation; // mean orientation

        std::vector<double> q_new;
        if (!cartesianToJointIK(ik_pose, move_group.getRobotModel(), q_mean, q_new)) {
            RCLCPP_WARN(logger,
                "IK failed for dragged target (%.3f, %.3f, %.3f) — keeping previous.",
                tpose.position.x, tpose.position.y, tpose.position.z);
            return;
        }
        q_target = q_new;

        // t_target uses the dragged EEF position; blend offset uses q_new (joints)
        auto traj = generateToTarget(promps, mean_traj, eef_mean, tpose.position, q_new, logger);
        auto eef  = computeEEFPath(traj, move_group.getRobotModel());

        publishOrange(eef);
        saveEEFPathToCSV(eef, "/tmp/promp_eef_trajectory.csv", logger);
        RCLCPP_INFO(logger, "Orange regenerated for new target — executing...");
        executeTraj(traj);
    };

    // Initial orange (default target)
    {
        auto tpos = jointToCartesian(q_target, move_group.getRobotModel()).position;
        auto traj = generateToTarget(promps, mean_traj, eef_mean, tpos, q_target, logger);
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
