"""Master Launch RAMABOT V3 Mode 3: D435-Only Human Following + Crowd Tracking.

1) Tes aman (robot diam, hanya deteksi + crowd tracking + depth shield):
   ros2 launch rama_vision_follow d435_crowd_follow_launch.py cam_x:=0.10 cam_z:=0.90 cam_pitch_deg:=0.0

2) Mode aktif (robot bergerak mengikuti target terkunci):
   ros2 launch rama_vision_follow d435_crowd_follow_launch.py follower:=true cam_x:=0.10 cam_z:=0.90 cam_pitch_deg:=0.0
"""
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def make_nodes(context):
    lc = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    params = os.path.join(get_package_share_directory('rama_vision_follow'), 'config', 'vision_follow_params.yaml')
    actions = []

    # 1. Static TF base_footprint -> camera_link (hasil ukur fisik mounting D435)
    actions.append(Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='d435_camera_tf',
        arguments=[
            '--x', lc('cam_x'), '--y', lc('cam_y'), '--z', lc('cam_z'),
            '--roll', '0',
            '--pitch', str(math.radians(float(lc('cam_pitch_deg')))),
            '--yaw', str(math.radians(float(lc('cam_yaw_deg')))),
            '--frame-id', 'base_footprint',
            '--child-frame-id', 'camera_link',
        ],
    ))

    # 2. Intel RealSense D435 (isolasi argumen agar rs_launch.py tidak mengeluarkan warning cam_x/cam_z)
    if lc('camera') == 'true':
        rs_launch = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
        rs_profile = lc('profile')
        actions.append(GroupAction(
            scoped=True,
            forwarding=False,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(rs_launch),
                    launch_arguments={
                        'camera_namespace': 'camera',
                        'camera_name': 'camera',
                        'depth_module.depth_profile': rs_profile,
                        'rgb_camera.color_profile': rs_profile,
                        'depth_module.profile': rs_profile,
                        'rgb_camera.profile': rs_profile,
                        'align_depth.enable': 'true',
                        'pointcloud.enable': 'false',
                        'spatial_filter.enable': 'true',
                        'temporal_filter.enable': 'true',
                        'enable_gyro': 'false',
                        'enable_accel': 'false',
                        'publish_tf': 'true',
                    }.items(),
                )
            ],
        ))

    # 3. Integrasi langsung dengan mapping_odom_bridge.py milik RAMABOT V3 (/dev/m5stack)
    if lc('bridge') == 'true':
        actions.append(Node(
            package='rama_navigation',
            executable='mapping_odom_bridge.py',
            name='mapping_odom_bridge',
            output='screen',
            parameters=[{
                'serial_port': lc('m5_port'),
                'baud_rate': 115200,
                'odom_frame': 'odom',
                'base_frame': 'base_footprint',
            }],
        ))

    # 4. Crowd Detector + Depth Shield & Safe Follower
    actions.append(Node(
        package='rama_vision_follow',
        executable='crowd_detector',
        name='crowd_detector',
        output='screen',
        parameters=[params],
        condition=IfCondition(LaunchConfiguration('detector')),
    ))
    actions.append(Node(
        package='rama_vision_follow',
        executable='safe_follower',
        name='safe_follower',
        output='screen',
        parameters=[params],
        condition=IfCondition(LaunchConfiguration('follower')),
    ))

    if lc('enable_foxglove') == 'true':
        actions.append(Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge',
            output='screen',
            parameters=[{'port': 8765, 'address': '0.0.0.0', 'use_sim_time': False}],
        ))

    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('cam_x', default_value='0.10'),
        DeclareLaunchArgument('cam_y', default_value='0.0'),
        DeclareLaunchArgument('cam_z', default_value='0.90'),
        DeclareLaunchArgument('cam_pitch_deg', default_value='0.0'),
        DeclareLaunchArgument('cam_yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('profile', default_value='424x240x15'),
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('bridge', default_value='true'),
        DeclareLaunchArgument('m5_port', default_value='/dev/m5stack'),
        DeclareLaunchArgument('detector', default_value='true'),
        DeclareLaunchArgument('follower', default_value='false'),
        DeclareLaunchArgument('enable_foxglove', default_value='true'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=make_nodes)])
