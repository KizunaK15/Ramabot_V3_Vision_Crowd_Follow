#!/usr/bin/env python3
"""Kendali Pengikut Manusia 20 Hz: Gerak Penuh dari Kamera D435 + Obstacle Avoidance 2D LiDAR.

Arsitektur Mode 3 RAMABOT V3:
  - Target & lintasan pengejaran (pursuit) 100% dari kamera Intel RealSense D435:
      /human_detection/target_pose        (PoseStamped, frame odom)
      /human_detection/lock_status        (String)
  - Penghindaran rintangan (obstacle avoidance) dari 2D LiDAR RPLIDAR A2M8 (/scan)
    yang difusikan dengan perisai 3D overhang D435 (/human_detection/obstacle_clearance):
      * Masking otomatis kaki target terkunci pada /scan agar target tidak dianggap halangan.
      * Pencarian celah koridor 0.62 m dengan batas defleksi FOV kamera (<= 28.6 deg)
        agar robot mengelilingi rintangan tanpa kehilangan target dari frame kamera.
  - Keluaran:
      /cmd_vel                            (Twist, slew-rate limited ke M5Stack Core Grey)
      /follower/state                     (String)
      /follower/lidar_clearance           (Vector3: x=left, y=center, z=right [m])
      /follower/set_enabled               (Service std_srvs/SetBool untuk pause/resume gerak)
"""
import math
from collections import deque

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import SetBool

from rama_vision_follow.lidar_avoidance import LidarObstacleAvoidance
from rama_vision_follow.tf_utils import apply_transform, tf_to_matrix


class SafeFollowerNode(Node):
    def __init__(self):
        super().__init__('safe_follower')
        p = self.declare_parameter

        self.base_frame = p('base_frame', 'base_footprint').value
        self.scan_topic = p('scan_topic', '/scan').value
        self.use_lidar_avoidance = bool(p('use_lidar_avoidance', True).value)
        self.fuse_depth_overhang = bool(p('fuse_depth_overhang', True).value)
        self.scan_timeout = float(p('scan_timeout', 0.65).value)

        self.d_ref = float(p('standoff_distance', 1.15).value)
        self.d_stop = float(p('emergency_stop_dist', 0.70).value)
        self.db_d = float(p('distance_deadband', 0.12).value)
        self.db_yaw = float(p('yaw_deadband', 0.08).value)

        self.kv = float(p('kp_linear', 0.55).value)
        self.kw = float(p('kp_angular', 1.25).value)
        self.v_max = float(p('max_linear_vel', 0.35).value)
        self.v_rev = float(p('max_reverse_vel', 0.0).value)
        self.w_max = float(p('max_angular_vel', 0.80).value)
        self.a_v = float(p('max_linear_accel', 0.55).value)
        self.a_w = float(p('max_angular_accel', 1.35).value)

        self.obs_stop_dist = float(p('obs_stop_dist', 0.58).value)
        self.obs_slow_dist = float(p('obs_slow_dist', 1.15).value)
        self.obs_avoid_gain = float(p('obs_avoid_gain', 0.45).value)

        self.lidar_avoid = LidarObstacleAvoidance(
            min_range=float(p('lidar_min_range', 0.14).value),
            max_range=float(p('lidar_max_range', 3.20).value),
            body_half_x=float(p('body_half_x', 0.305).value),
            body_half_y=float(p('body_half_y', 0.265).value),
            corridor_half_width=float(p('corridor_half_width', 0.31).value),
            obs_stop_dist=self.obs_stop_dist,
            obs_slow_dist=self.obs_slow_dist,
            side_pinch_dist=float(p('side_pinch_dist', 0.32).value),
            mask_radius_long=float(p('target_mask_long', 0.62).value),
            mask_radius_lat=float(p('target_mask_lat', 0.42).value),
            max_fov_deflection=float(p('max_fov_deflection', 0.50).value),
        )

        self.timeout = float(p('target_timeout', 0.85).value)
        self.rate = float(p('rate', 20.0).value)
        self.enabled = bool(p('enabled', True).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_subscription(PoseStamped, '/human_detection/target_pose', self.target_cb, 10)
        self.create_subscription(String, '/human_detection/lock_status', self.status_cb, 10)
        self.create_subscription(Vector3, '/human_detection/obstacle_clearance', self.clr_cb, 10)
        self.create_subscription(LaserScan, self.scan_topic, self.scan_cb, qos_profile_sensor_data)

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_state = self.create_publisher(String, '/follower/state', 10)
        self.pub_lidar_clr = self.create_publisher(Vector3, '/follower/lidar_clearance', 10)
        self.create_service(SetBool, '/follower/set_enabled', self.set_enabled_cb)

        self.target = None
        self.last_rx = None
        self.latest_scan = None
        self.last_scan_rx = None
        self.T_base_laser = None
        self.status = 'UNLOCKED'
        self.depth_clr = (9.99, 9.99, 9.99)
        self.d_hist = deque(maxlen=5)
        self.y_hist = deque(maxlen=3)
        self.v = 0.0
        self.w = 0.0
        self.dt = 1.0 / self.rate

        self.create_timer(self.dt, self.loop)
        self.get_logger().info(
            f'SafeFollowerNode aktif @ {self.rate:.0f} Hz | '
            f'Camera Pursuit + 2D LiDAR Avoidance ({self.scan_topic})={self.use_lidar_avoidance} | '
            f'standoff={self.d_ref} m | obs_stop={self.obs_stop_dist} m'
        )

    def set_enabled_cb(self, req: SetBool.Request, res: SetBool.Response):
        self.enabled = bool(req.data)
        if not self.enabled:
            self.v = 0.0
            self.w = 0.0
            self.pub_cmd.publish(Twist())
        res.success = True
        res.message = f'Follower gerak kamera={"AKTIF" if self.enabled else "DIHENTIKAN"}'
        return res

    def target_cb(self, msg: PoseStamped):
        self.target = msg
        self.last_rx = self.get_clock().now()

    def status_cb(self, msg: String):
        self.status = msg.data.split(':', 1)[0]

    def clr_cb(self, msg: Vector3):
        self.depth_clr = (float(msg.x), float(msg.y), float(msg.z))

    def scan_cb(self, msg: LaserScan):
        self.latest_scan = msg
        self.last_scan_rx = self.get_clock().now()

    def _get_laser_tf(self, laser_frame: str):
        if self.T_base_laser is not None:
            return self.T_base_laser
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, laser_frame, Time())
            self.T_base_laser = tf_to_matrix(tf)
            return self.T_base_laser
        except Exception:
            self.get_logger().warn(
                f'Menunggu TF {self.base_frame} <- {laser_frame} dari robot_state_publisher...',
                throttle_duration_sec=4.0,
            )
            return None

    def target_in_base(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.target.header.frame_id, Time())
        except Exception:
            return None
        x, y, _ = apply_transform(tf_to_matrix(tf), (self.target.pose.position.x, self.target.pose.position.y, 0.0))
        return x, y

    def _publish_lidar_clearance(self, sec: dict):
        msg = Vector3()
        msg.x = float(min(sec.get('left', 9.99), 9.99))
        msg.y = float(min(sec.get('center', 9.99), 9.99))
        msg.z = float(min(sec.get('right', 9.99), 9.99))
        self.pub_lidar_clr.publish(msg)

    def send(self, tv: float, tw: float, reason: str):
        self.v += max(-self.a_v * self.dt, min(self.a_v * self.dt, tv - self.v))
        self.w += max(-self.a_w * self.dt, min(self.a_w * self.dt, tw - self.w))
        if reason in ('ESTOP', 'OBS_STOP', 'LIDAR_STOP', 'DISABLED'):
            self.v = 0.0
        if abs(self.v) < 1e-3 and tv == 0.0:
            self.v = 0.0
        if abs(self.w) < 1e-3 and tw == 0.0:
            self.w = 0.0
        cmd = Twist()
        cmd.linear.x = float(self.v)
        cmd.angular.z = float(self.w)
        self.pub_cmd.publish(cmd)
        self.pub_state.publish(String(data=reason))

    def loop(self):
        now = self.get_clock().now()
        xy = self.target_in_base() if (self.target is not None and self.status in ('LOCKED', 'PREDICT')) else None

        # Evaluasi 2D LiDAR setiap siklus (termasuk saat diam agar telemetri HUD & Foxglove selalu hidup)
        lidar_pts = None
        lidar_fresh = (
            self.use_lidar_avoidance
            and self.latest_scan is not None
            and self.last_scan_rx is not None
            and (now - self.last_scan_rx).nanoseconds * 1e-9 <= self.scan_timeout
        )
        if lidar_fresh:
            T_bl = self._get_laser_tf(self.latest_scan.header.frame_id)
            if T_bl is not None:
                lidar_pts = self.lidar_avoid.extract_points_base(self.latest_scan, T_bl, target_xy=xy)
                self._publish_lidar_clearance(self.lidar_avoid.sector_clearances(lidar_pts))

        if not self.enabled:
            return self.send(0.0, 0.0, 'DISABLED')
        if self.status not in ('LOCKED', 'PREDICT'):
            self.d_hist.clear()
            self.y_hist.clear()
            return self.send(0.0, 0.0, f'WAIT_{self.status}')
        if self.last_rx is None or (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            return self.send(0.0, 0.0, 'STALE')
        if xy is None:
            return self.send(0.0, 0.0, 'NO_TF')

        # 1. Perintah gerak utama 100% dari pembacaan target kamera D435
        self.d_hist.append(math.hypot(*xy))
        self.y_hist.append(math.atan2(xy[1], xy[0]))
        dist = sorted(self.d_hist)[len(self.d_hist) // 2]
        yaw = sorted(self.y_hist)[len(self.y_hist) // 2]

        tw = 0.0 if abs(yaw) <= self.db_yaw else max(-self.w_max, min(self.w_max, self.kw * yaw))
        if dist < self.d_stop:
            return self.send(0.0, tw, 'ESTOP')

        err = dist - self.d_ref
        if abs(err) <= self.db_d:
            tv = 0.0
        elif err > 0.0:
            tv = min(self.v_max, self.kv * err * max(0.25, math.cos(min(abs(yaw), math.pi / 2.0))))
        else:
            tv = max(self.v_rev, self.kv * err)

        reason = self.status
        clr_c_log = self.depth_clr[1]

        # 2. Lapisan Obstacle Avoidance: Prioritas 2D LiDAR (/scan) + Fusi Overhang 3D D435
        if lidar_pts is not None:
            tv, tw, avoid_state, sec = self.lidar_avoid.modulate_pursuit(
                pts=lidar_pts,
                tv_cam=tv,
                tw_cam=tw,
                dist_target=dist,
                yaw_target=yaw,
                kw=self.kw,
                w_max=self.w_max,
                depth_clr=self.depth_clr,
                fuse_depth=self.fuse_depth_overhang,
            )
            clr_c_log = sec['center']
            if avoid_state is not None:
                reason = avoid_state
                if reason == 'LIDAR_STOP':
                    return self.send(0.0, tw, reason)
        else:
            # Fallback otomatis ke D435 Depth Shield bila /scan dimatikan atau belum aktif
            if self.use_lidar_avoidance:
                self.get_logger().warn(
                    '2D LiDAR (/scan) belum diterima/stale; fallback sementara ke D435 Depth Shield.',
                    throttle_duration_sec=5.0,
                )
            clr_l, clr_c, clr_r = self.depth_clr
            clr_c_log = clr_c
            if tv > 0.0:
                if clr_c <= self.obs_stop_dist:
                    steer_dir = 1.0 if clr_l >= clr_r else -1.0
                    tw = max(-self.w_max, min(self.w_max, steer_dir * self.obs_avoid_gain))
                    return self.send(0.0, tw, 'OBS_STOP')
                elif clr_c < self.obs_slow_dist:
                    ratio = (clr_c - self.obs_stop_dist) / max(self.obs_slow_dist - self.obs_stop_dist, 0.05)
                    tv *= max(0.15, min(1.0, ratio))
                    steer_dir = 1.0 if clr_l >= clr_r else -1.0
                    tw = max(-self.w_max, min(self.w_max, tw + steer_dir * self.obs_avoid_gain * (1.0 - ratio)))
                    reason = 'OBS_AVOID'

        self.send(tv, tw, reason)
        self.get_logger().info(
            f'[{reason}] d={dist:.2f}m yaw={math.degrees(yaw):.0f}deg '
            f'lidarC={clr_c_log:.2f}m v={self.v:.2f} w={self.w:.2f}',
            throttle_duration_sec=0.5,
        )


def main(args=None):
    rclpy.init(args=args)
    node = SafeFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub_cmd.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
