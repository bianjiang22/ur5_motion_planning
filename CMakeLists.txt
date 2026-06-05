cmake_minimum_required(VERSION 3.8)
project(ur5_motion_planning)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(interactive_markers REQUIRED)
find_package(Eigen3 REQUIRED)

# ── motion_planning_node ───────────────────────────────────────────────────
add_executable(motion_planning_node src/motion_planning_node.cpp)

ament_target_dependencies(motion_planning_node
  rclcpp
  moveit_ros_planning_interface
  moveit_msgs
  geometry_msgs
  shape_msgs
)

# ── promp_ur5_demo ─────────────────────────────────────────────────────────
add_executable(promp_ur5_demo src/promp_ur5_demo.cpp)

target_include_directories(promp_ur5_demo PRIVATE
  ${EIGEN3_INCLUDE_DIRS}
  /home/bianjiang/Tools/promp/include
)

target_link_libraries(promp_ur5_demo
  /home/bianjiang/Tools/promp/build/libpromp.so
)

ament_target_dependencies(promp_ur5_demo
  rclcpp
  moveit_ros_planning_interface
  moveit_msgs
  geometry_msgs
  shape_msgs
  trajectory_msgs
  visualization_msgs
  interactive_markers
)

# ── Install ────────────────────────────────────────────────────────────────
install(TARGETS
  motion_planning_node
  promp_ur5_demo
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
