"""Master Launch RAMABOT V3 Mode 3: Gerak Penuh Kamera D435 + Obstacle Avoidance 2D LiDAR (RPLIDAR A2M8).

Arsitektur:
  - Deteksi, Multi-Object Crowd Tracking, & perintah gerak pengejaran: 100% dari Intel RealSense D435.
  - Penghindaran rintangan (Obstacle Avoidance 360 deg, tanpa peta/Nav2): RPLIDAR A2M8 (/scan) + D435 overhang.

1) Gerak penuh aktif (default follower:=true, use_lidar:=true):
   ros2 launch rama_vision_follow d435_crowd_follow_launch.py

2) Uji statis tanpa menggerakkan roda (follower:=false):
   ros2 launch rama_vision_follow d435_crowd_follow_launch.py follower:=false
"""
import math
import os
import xacro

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
    runtime_override = os.path.expanduser('~/ramabot_waypoints/vision_runtime_override.yaml')
    param_list = [params, runtime_override] if os.path.exists(runtime_override) else [params]
    use_lidar = (lc('use_lidar').lower() == 'true')
    actions = []

    # 1. Static TF base_footprint -> camera_link (mounting fisik Intel RealSense D435)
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

    # 2. URDF RAMABOT V3 + 2D LiDAR RPLIDAR A2M8 (MURNI sebagai Obstacle Avoidance 360 deg, tanpa AMCL/Nav2)
    if use_lidar:
        pkg_rama_nav = get_package_share_directory('rama_navigation')
        pkg_sllidar = get_package_share_directory('sllidar_ros2')
        xacro_file = os.path.join(pkg_rama_nav, 'urdf', 'robot.urdf.xacro')
        robot_desc = xacro.process_file(xacro_file, mappings={'use_ros2_control': 'false'}).toxml()

        actions.append(Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_desc, 'use_sim_time': False}],
        ))

        lidar_port = lc('lidar_port')
        sllidar_launch = os.path.join(pkg_sllidar, 'launch', 'sllidar_a2m8_launch.py')
        actions.append(GroupAction(
            scoped=True,
            forwarding=False,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(sllidar_launch),
                    launch_arguments={
                        'serial_port': lidar_port,
                        'serial_baudrate': '115200',
                        'frame_id': 'laser_frame',
                        'inverted': 'false',
                        'angle_compensate': 'true',
                        'scan_mode': 'Sensitivity',
                        'topic_name': '/scan_raw',
                    }.items(),
                )
            ],
        ))

        # Filter tepat batas bodi fisik 0.57 x 0.50 m (laser_frame berada di x_base = -0.075 m)
        actions.append(Node(
            package='rama_navigation',
            executable='scan_body_filter.py',
            name='scan_body_filter',
            output='screen',
            parameters=[{
                'body_min_x': -0.24,
                'body_max_x': 0.37,
                'body_half_y': 0.265,
                'use_sim_time': False,
            }],
        ))

    # 3. Intel RealSense D435 (RGB 30Hz untuk KLT mulus + Depth 15Hz untuk memangkas 50% beban CPU rs2::align)
    if lc('camera').lower() == 'true':
        rs_launch = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
        color_prof = lc('color_profile')
        depth_prof = lc('depth_profile')
        actions.append(GroupAction(
            scoped=True,
            forwarding=False,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(rs_launch),
                    launch_arguments={
                        'camera_namespace': 'camera',
                        'camera_name': 'camera',
                        'rgb_camera.color_profile': color_prof,
                        'depth_module.depth_profile': depth_prof,
                        'align_depth.enable': 'true',
                        'pointcloud.enable': 'false',
                        'spatial_filter.enable': 'false',
                        'temporal_filter.enable': 'false',
                        'enable_infra1': 'false',
                        'enable_infra2': 'false',
                        'enable_gyro': 'false',
                        'enable_accel': 'false',
                        'publish_tf': 'true',
                    }.items(),
                )
            ],
        ))

    # 4. Bridge Serial Odometri & Motor M5Stack Core Grey (/dev/m5stack <-> /odom & /cmd_vel)
    if lc('bridge').lower() == 'true':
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
                'invert_yaw': False,
                'use_sim_time': False,
            }],
        ))

    # 5. Crowd Detector (D435 Target + Crowd Re-ID) & Safe Follower (Camera Pursuit + 2D LiDAR Avoidance)
    actions.append(Node(
        package='rama_vision_follow',
        executable='crowd_detector',
        name='crowd_detector',
        output='screen',
        parameters=param_list,
        condition=IfCondition(LaunchConfiguration('detector')),
    ))
    actions.append(Node(
        package='rama_vision_follow',
        executable='safe_follower',
        name='safe_follower',
        output='screen',
        parameters=param_list + [{'use_lidar_avoidance': use_lidar}],
        condition=IfCondition(LaunchConfiguration('follower')),
    ))

    if lc('enable_foxglove').lower() == 'true':
        actions.append(Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge',
            output='screen',
            parameters=[{
                'port': 8765,
                'address': '0.0.0.0',
                'send_buffer_limit': 30000000,
                'best_effort_qos_topic_whitelist': ['(/scan.*)|(/camera/.*)|(/unilidar/.*)'],
                'use_sim_time': False,
            }],
        ))

    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('cam_x', default_value='0.10'),
        DeclareLaunchArgument('cam_y', default_value='0.0'),
        DeclareLaunchArgument('cam_z', default_value='0.90'),
        DeclareLaunchArgument('cam_pitch_deg', default_value='0.0'),
        DeclareLaunchArgument('cam_yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('color_profile', default_value='424x240x30'),
        DeclareLaunchArgument('depth_profile', default_value='424x240x15'),
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('use_lidar', default_value='true'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/rplidar'),
        DeclareLaunchArgument('bridge', default_value='true'),
        DeclareLaunchArgument('m5_port', default_value='/dev/m5stack'),
        DeclareLaunchArgument('detector', default_value='true'),
        DeclareLaunchArgument('follower', default_value='true'),
        DeclareLaunchArgument('enable_foxglove', default_value='true'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=make_nodes)])
