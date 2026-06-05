#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <geometry_msgs/msg/pose.hpp>

#include <thread>
#include <vector>
#include <cmath>

static const std::string PLANNING_GROUP = "ur_manipulator";

using MoveGroup = moveit::planning_interface::MoveGroupInterface;
using Plan      = MoveGroup::Plan;
using ErrCode   = moveit::planning_interface::MoveItErrorCode;

// ── Helpers ────────────────────────────────────────────────────────────────

static bool planAndExecute(MoveGroup& mg, Plan& plan, const rclcpp::Logger& log,
                           const std::string& label)
{
    RCLCPP_INFO(log, "-- %s", label.c_str());
    mg.setStartStateToCurrentState();
    if (mg.plan(plan) == ErrCode::SUCCESS) {
        RCLCPP_INFO(log, "   Plan found (%.2fs). Executing...", plan.planning_time_);
        mg.execute(plan);
        return true;
    }
    RCLCPP_WARN(log, "   Planning failed — skipping.");
    return false;
}

// ── Box obstacle ───────────────────────────────────────────────────────────

// Box sits on the floor (z=0) in front of the robot:
//   centre  x=0.40  y=0.00  z=0.125  (half-height)
//   size    0.12 x 0.12 x 0.25 m
//   top     z = 0.25 m
static const double BOX_X      = 0.40;
static const double BOX_Y      = 0.00;
static const double BOX_HEIGHT = 0.25;   // full height
static const double BOX_TOP    = BOX_HEIGHT;

static void addBox(moveit::planning_interface::PlanningSceneInterface& psi,
                   const rclcpp::Logger& log)
{
    moveit_msgs::msg::CollisionObject box;
    box.header.frame_id = "base_link";
    box.id              = "obstacle_box";
    box.operation       = moveit_msgs::msg::CollisionObject::ADD;

    shape_msgs::msg::SolidPrimitive shape;
    shape.type       = shape_msgs::msg::SolidPrimitive::BOX;
    shape.dimensions = {0.12, 0.12, BOX_HEIGHT};   // W x D x H

    geometry_msgs::msg::Pose pose;
    pose.orientation.w = 1.0;
    pose.position.x    = BOX_X;
    pose.position.y    = BOX_Y;
    pose.position.z    = BOX_HEIGHT / 2.0;   // centre so base sits at z=0

    box.primitives.push_back(shape);
    box.primitive_poses.push_back(pose);
    psi.applyCollisionObject(box);

    RCLCPP_INFO(log, "Box added: top=z=%.2f m  EEF will cross at z=%.2f m",
                BOX_TOP, BOX_TOP + 0.20);
}

// ── Main ───────────────────────────────────────────────────────────────────

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);
    auto node = rclcpp::Node::make_shared("ur5_motion_planner", options);

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    std::thread spin_thread([&executor]() { executor.spin(); });

    auto logger = node->get_logger();

    MoveGroup move_group(node, PLANNING_GROUP);
    moveit::planning_interface::PlanningSceneInterface psi;

    move_group.setMaxVelocityScalingFactor(0.2);
    move_group.setMaxAccelerationScalingFactor(0.2);
    move_group.setPlanningTime(10.0);

    RCLCPP_INFO(logger, "Planning frame : %s", move_group.getPlanningFrame().c_str());
    RCLCPP_INFO(logger, "End-effector   : %s", move_group.getEndEffectorLink().c_str());

    rclcpp::sleep_for(std::chrono::seconds(2));

    // ── 0. Add box ────────────────────────────────────────────────────────
    addBox(psi, logger);
    rclcpp::sleep_for(std::chrono::seconds(1));

    const double PI   = M_PI;
    const double SWEEP_Z = BOX_TOP + 0.20;   // 0.45 m — clear above box top
    const double SWEEP_X = BOX_X;
    const double SIDE_Y  = 0.28;             // half-span either side of box

    Plan plan;

    // ── 1. Home ───────────────────────────────────────────────────────────
    move_group.setJointValueTarget({0.0, -PI/2, 0.0, -PI/2, 0.0, 0.0});
    planAndExecute(move_group, plan, logger, "Home position");
    rclcpp::sleep_for(std::chrono::seconds(2));

    // ── 2. Move to LEFT side of box (y = +SIDE_Y) ─────────────────────────
    // Record EEF orientation from home — we keep it fixed for the whole sweep.
    auto home_eef      = move_group.getCurrentPose().pose;
    auto sweep_orient  = home_eef.orientation;   // reuse home orientation

    geometry_msgs::msg::Pose left_pose;
    left_pose.orientation = sweep_orient;
    left_pose.position.x  = SWEEP_X;
    left_pose.position.y  = +SIDE_Y;
    left_pose.position.z  = SWEEP_Z;

    move_group.setPoseTarget(left_pose);
    planAndExecute(move_group, plan, logger, "Approach left side of box");
    rclcpp::sleep_for(std::chrono::seconds(2));

    // ── 3. Cartesian sweep: LEFT → ABOVE → RIGHT ──────────────────────────
    RCLCPP_INFO(logger,
        "-- Cartesian sweep  y=+%.2f → y=0.00 → y=-%.2f  at z=%.2f m",
        SIDE_Y, SIDE_Y, SWEEP_Z);

    // Build three waypoints at constant x and z, sweeping y
    auto make_wp = [&](double y) {
        geometry_msgs::msg::Pose p;
        p.orientation = sweep_orient;
        p.position.x  = SWEEP_X;
        p.position.y  = y;
        p.position.z  = SWEEP_Z;
        return p;
    };

    std::vector<geometry_msgs::msg::Pose> waypoints = {
        make_wp(+SIDE_Y),    // start: left  side  (already here)
        make_wp( 0.00),      // mid:   above box centre
        make_wp(-SIDE_Y),    // end:   right side
    };

    moveit_msgs::msg::RobotTrajectory cart_traj;
    move_group.setStartStateToCurrentState();
    double fraction = move_group.computeCartesianPath(
        waypoints, 0.005 /*step*/, 0.0 /*jump*/, cart_traj);

    RCLCPP_INFO(logger, "   Cartesian coverage: %.1f%%", fraction * 100.0);

    if (fraction >= 0.9) {
        Plan cart_plan;
        cart_plan.trajectory_ = cart_traj;
        move_group.execute(cart_plan);
        RCLCPP_INFO(logger,
            "   End-effector crossed from y=+%.2f to y=-%.2f above the box.",
            SIDE_Y, SIDE_Y);
    } else {
        RCLCPP_WARN(logger,
            "   Cartesian path only %.0f%% complete. "
            "Try adjusting SWEEP_Z or SIDE_Y.", fraction * 100.0);
    }
    rclcpp::sleep_for(std::chrono::seconds(2));

    // ── 4. Return home ────────────────────────────────────────────────────
    move_group.setJointValueTarget({0.0, -PI/2, 0.0, -PI/2, 0.0, 0.0});
    planAndExecute(move_group, plan, logger, "Return home");

    RCLCPP_INFO(logger, "Motion sequence complete.");

    rclcpp::shutdown();
    spin_thread.join();
    return 0;
}
