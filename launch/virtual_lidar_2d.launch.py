from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, TextSubstitution, PythonExpression, PathJoinSubstitution
from launch_ros.actions import Node

import os

def generate_launch_description():
  config_arg = DeclareLaunchArgument(
    "config",
    default_value=TextSubstitution(text="virtual_lidar_2d"))

  pkg_dir = get_package_share_directory("usb_cam")
  
  config = LaunchConfiguration("config")
  param_path = PathJoinSubstitution([
    TextSubstitution(text=pkg_dir),
    TextSubstitution(text="config"),
    PythonExpression(["'", config, "'", " + " , "\"_params.yaml\""])
  ])
  calib_info_path = PathJoinSubstitution([
    TextSubstitution(text=pkg_dir),
    TextSubstitution(text="config"),
    TextSubstitution(text="calib_result.json")
  ])
  
  return LaunchDescription([
    config_arg,
    Node(
      package="usb_cam",
      executable="virtual_lidar_2d_node_exe",
      name="virtual_lidar_2d_node",
      parameters=[
        param_path,
        {"calib_info_path": calib_info_path}
      ],
      output="screen"
      # prefix=['xterm -e gdb -ex run --args'],
    )
  ])