#!/usr/bin/env python3
"""Kendali Pengikut Manusia 25 Hz: Velocity-Feedforward Pursuit + Active Search + 2D LiDAR Avoidance.

Kontribusi Kendali Mode 3 RAMABOT V3:
  1. Velocity-Feedforward + Standoff Control: memadukan error jarak dengan kecepatan radial Kalman
     target dari kamera D435 agar robot mampu mengimbangi laju jalan manusia (hingga 0.52 m/s).
  2. Kompensasi Deadzone Kinematik M5Stack (MOTOR_MIN_PWM=38, TRACK_WIDTH=0.230 m): mengangkat
     kecepatan sudut rotasi di tempat di atas ambang efektif (0.98 rad/s) dengan histeresis halus
     agar robot tidak tertahan gesekan statis saat memutar mencari/mengikuti target.
  3. Active Target Recovery (SEARCH_LKP -> SEARCH_SCAN):
     - Saat target keluar FOV / berbelok di tikungan, robot bergerak aman menuju Last-Known-Position
       (SEARCH_LKP) dikawal penuh oleh 2D LiDAR, lalu melakukan sapuan rotasi terarah ke sisi keluar
       terakhir (SEARCH_SCAN) hingga target ter-Re-ID kembali atau auto-release bersih.
  4. 2D LiDAR Swept-Corridor Obstacle Avoidance (RPLIDAR A2M8 /scan + D435 3D Overhang).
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
        self.db_d = float(p('distance_deadband', 0.10).value)
        self.db_yaw = float(p('yaw_deadband', 0.08).value)

        self.kv = float(p('kp_linear', 0.65).value)
        self.kff = float(p('k_feedforward', 0.65).value)
        self.kw = float(p('kp_angular', 2.00).value)
        self.v_max = float(p('max_linear_vel', 0.52).value)
        self.v_rev = float(p('max_reverse_vel', 0.0).value)
        self.w_max = float(p('max_angular_vel', 1.65).value)
        self.min_inplace_w = float(p('min_inplace_angular_vel', 0.96).value)
        self.a_v = float(p('max_linear_accel', 0.65).value)
        self.a_w = float(p('max_angular_accel', 2.20).value)

        # Parameter Pencarian Aktif (SEARCH_LKP -> SEARCH_SCAN)
        self.enable_active_search = bool(p('enable_active_search', True).value)
        self.lkp_arrive_dist = float(p('search_lkp_arrive_dist', 0.92).value)
        self.lkp_timeout = float(p('search_lkp_timeout', 2.4).value)
        self.search_v_max = float(p('search_linear_vel', 0.32).value)
        self.search_w = float(p('search_angular_vel', 1.05).value)

        self.obs_stop_dist = float(p('obs_stop_dist', 0.58).value)
        self.obs_slow_dist = float(p('obs_slow_dist', 1.15).value)
        self.obs_avoid_gain = float(p('obs_avoid_gain', 0.55).value)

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
        self.rate = float(p('rate', 25.0).value)
        self.enabled = bool(p('enabled', True).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_subscription(PoseStamped, '/human_detection/target_pose', self.target_cb, 10)
        self.create_subscription(Vector3, '/human_detection/target_kinematics', self.kin_cb, 10)
        self.create_subscription(String, '/human_detection/lock_status', self.status_cb, 10)
        self.create_subscription(Vector3, '/human_detection/obstacle_clearance', self.clr_cb, 10)
        self.create_subscription(LaserScan, self.scan_topic, self.scan_cb, qos_profile_sensor_data)

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_state = self.create_publisher(String, '/follower/state', 10)
        self.pub_lidar_clr = self.create_publisher(Vector3, '/follower/lidar_clearance', 10)
        self.create_service(SetBool, '/follower/set_enabled', self.set_enabled_cb)

        self.target = None
        self.last_rx = None
        self.target_vel_odom = (0.0, 0.0)
        self.exit_dir = 1.0
        self.v_rad_filt = 0.0

        self.latest_scan = None
        self.last_scan_rx = None
        self.T_base_laser = None
        self.status = 'UNLOCKED'
        self.depth_clr = (9.99, 9.99, 9.99)
        self.d_hist = deque(maxlen=4)
        self.y_hist = deque(maxlen=3)
        self.v = 0.0
        self.w = 0.0
        self.dt = 1.0 / self.rate

        self._search_start_t = None
        self._scan_start_t = None

        self.create_timer(self.dt, self.loop)
        self.get_logger().info(
            f'SafeFollowerNode aktif @ {self.rate:.0f} Hz | '
            f'Feedforward Pursuit + Active Search + 2D LiDAR Avoidance={self.use_lidar_avoidance}'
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

    def kin_cb(self, msg: Vector3):
        self.target_vel_odom = (float(msg.x), float(msg.y))
        self.exit_dir = 1.0 if msg.z >= 0.0 else -1.0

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
            return None

    def target_and_vel_in_base(self):
        if self.target is None:
            return None, (0.0, 0.0)
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.target.header.frame_id, Time())
        except Exception:
            return None, (0.0, 0.0)
        T = tf_to_matrix(tf)
        x, y, _ = apply_transform(T, (self.target.pose.position.x, self.target.pose.position.y, 0.0))
        vx_o, vy_o = self.target_vel_odom
        vx_b = float(T[0, 0] * vx_o + T[0, 1] * vy_o)
        vy_b = float(T[1, 0] * vx_o + T[1, 1] * vy_o)
        return (x, y), (vx_b, vy_b)

    def _compensate_angular_deadzone(self, tv: float, tw: float, yaw_err_abs: float) -> float:
        """Kompensasi deadzone MOTOR_MIN_PWM=38 pada M5Stack saat rotasi di tempat (tv ~ 0)."""
        if abs(tv) >= 0.04 or abs(tw) < 1e-3:
            return tw
        sgn = 1.0 if tw > 0.0 else -1.0
        if yaw_err_abs > 0.15:
            return sgn * max(abs(tw), self.min_inplace_w)
        if yaw_err_abs > self.db_yaw:
            return sgn * max(abs(tw), 0.82 * self.min_inplace_w)
        return 0.0

    def _publish_lidar_clearance(self, sec: dict):
        msg = Vector3()
        msg.x = float(min(sec.get('left', 9.99), 9.99))
        msg.y = float(min(sec.get('center', 9.99), 9.99))
        msg.z = float(min(sec.get('right', 9.99), 9.99))
        self.pub_lidar_clr.publish(msg)

    def send(self, tv: float, tw: float, reason: str):
        self.v += max(-self.a_v * self.dt, min(self.a_v * self.dt, tv - self.v))
        self.w += max(-self.a_w * self.dt, min(self.a_w * self.dt, tw - self.w))
        if reason in ('ESTOP', 'OBS_STOP', 'LIDAR_STOP', 'DISABLED', 'WAIT_STANDBY'):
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

    def _run_active_search(self, now, xy_lkp, lidar_pts, sec: dict):
        """Mode SEARCHING: 1) Maju aman ke LKP bila jauh, 2) Sapuan rotasi terarah mencari Re-ID."""
        if not self.enable_active_search:
            return self.send(0.0, 0.0, 'WAIT_SEARCHING')

        if self._search_start_t is None:
            self._search_start_t = now
            self._scan_start_t = None
        search_dt = (now - self._search_start_t).nanoseconds * 1e-9

        # Tahap A: Bergerak hati-hati mendekati Last-Known-Position (tikungan/pintu terakhir target terlihat)
        if (
            xy_lkp is not None
            and self._scan_start_t is None
            and search_dt < self.lkp_timeout
            and math.hypot(*xy_lkp) > self.lkp_arrive_dist
        ):
            dist_lkp = math.hypot(*xy_lkp)
            yaw_lkp = math.atan2(xy_lkp[1], xy_lkp[0]) + 0.14 * self.exit_dir
            tv = min(self.search_v_max, 0.50 * (dist_lkp - 0.65))
            tw = max(-self.w_max, min(self.w_max, self.kw * yaw_lkp))
            if lidar_pts is not None:
                tv, tw, avoid_st, _ = self.lidar_avoid.modulate_pursuit(
                    pts=lidar_pts, tv_cam=tv, tw_cam=tw, dist_target=dist_lkp,
                    yaw_target=yaw_lkp, kw=self.kw, w_max=self.w_max,
                    depth_clr=self.depth_clr, fuse_depth=self.fuse_depth_overhang,
                )
                if avoid_st == 'LIDAR_STOP':
                    self._scan_start_t = now
                else:
                    return self.send(tv, tw, 'SEARCH_LKP')
            elif self.depth_clr[1] > self.obs_stop_dist:
                return self.send(tv, tw, 'SEARCH_LKP')
            else:
                self._scan_start_t = now

        # Tahap B: Sapuan rotasi terarah (SEARCH_SCAN) menuju exit_dir lalu menyapu balik
        if self._scan_start_t is None:
            self._scan_start_t = now
        scan_dt = (now - self._scan_start_t).nanoseconds * 1e-9

        if scan_dt < 1.35:
            tw_scan = self.exit_dir * self.search_w
        elif scan_dt < 3.85:
            tw_scan = -self.exit_dir * self.search_w
        elif scan_dt < 5.15:
            tw_scan = self.exit_dir * (0.90 * self.search_w)
        else:
            tw_scan = 0.0

        # Cegah sudut bodi menyenggol dinding samping saat berputar mencari target
        if tw_scan > 0.0 and sec.get('pinch_l', 9.99) < self.lidar_avoid.side_pinch_dist:
            tw_scan = 0.0
        elif tw_scan < 0.0 and sec.get('pinch_r', 9.99) < self.lidar_avoid.side_pinch_dist:
            tw_scan = 0.0

        return self.send(0.0, tw_scan, 'SEARCH_SCAN')

    def loop(self):
        now = self.get_clock().now()
        xy, v_base = self.target_and_vel_in_base()
        mask_xy = xy if self.status in ('LOCKED', 'PREDICT') else None

        lidar_pts = None
        sec = {'left': 9.99, 'center': 9.99, 'right': 9.99, 'pinch_l': 9.99, 'pinch_r': 9.99}
        lidar_fresh = (
            self.use_lidar_avoidance
            and self.latest_scan is not None
            and self.last_scan_rx is not None
            and (now - self.last_scan_rx).nanoseconds * 1e-9 <= self.scan_timeout
        )
        if lidar_fresh:
            T_bl = self._get_laser_tf(self.latest_scan.header.frame_id)
            if T_bl is not None:
                lidar_pts = self.lidar_avoid.extract_points_base(self.latest_scan, T_bl, target_xy=mask_xy)
                sec = self.lidar_avoid.sector_clearances(lidar_pts)
                self._publish_lidar_clearance(sec)

        if not self.enabled:
            self._search_start_t = None
            return self.send(0.0, 0.0, 'DISABLED')

        if self.status == 'SEARCHING':
            self.d_hist.clear()
            self.y_hist.clear()
            self.v_rad_filt = 0.0
            is_lkp = (self.target is not None and self.target.pose.position.z < 0.0)
            return self._run_active_search(now, xy if is_lkp else None, lidar_pts, sec)

        self._search_start_t = None
        self._scan_start_t = None

        if self.status not in ('LOCKED', 'PREDICT'):
            self.d_hist.clear()
            self.y_hist.clear()
            self.v_rad_filt = 0.0
            return self.send(0.0, 0.0, f'WAIT_{self.status}')

        if self.last_rx is None or (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            return self.send(0.0, 0.0, 'STALE')
        if xy is None:
            return self.send(0.0, 0.0, 'NO_TF')

        # 1. Pengejaran Target Kamera D435 dengan Velocity Feedforward + Deadzone Compensation
        raw_d = math.hypot(*xy)
        self.d_hist.append(raw_d)
        self.y_hist.append(math.atan2(xy[1], xy[0]))
        dist = sorted(self.d_hist)[len(self.d_hist) // 2]
        yaw = sorted(self.y_hist)[len(self.y_hist) // 2]

        v_rad = (xy[0] * v_base[0] + xy[1] * v_base[1]) / max(raw_d, 0.30)
        self.v_rad_filt = 0.65 * self.v_rad_filt + 0.35 * max(-0.25, min(0.65, v_rad))

        tw = 0.0 if abs(yaw) <= self.db_yaw else max(-self.w_max, min(self.w_max, self.kw * yaw))
        if dist < self.d_stop:
            tw = self._compensate_angular_deadzone(0.0, tw, abs(yaw))
            return self.send(0.0, tw, 'ESTOP')

        err = dist - self.d_ref
        if abs(err) <= self.db_d and self.v_rad_filt < 0.08:
            tv = 0.0
        elif err > -self.db_d:
            v_des = self.kv * max(0.0, err) + self.kff * max(0.0, self.v_rad_filt)
            tv = min(self.v_max, v_des * max(0.25, math.cos(min(abs(yaw), math.pi / 2.0))))
        else:
            tv = max(self.v_rev, self.kv * err)

        tw = self._compensate_angular_deadzone(tv, tw, abs(yaw))
        reason = self.status
        clr_c_log = self.depth_clr[1]

        # 2. Lapisan Obstacle Avoidance: 2D LiDAR Swept-Corridor (/scan) + Fusi Overhang 3D D435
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
                    tw = self._compensate_angular_deadzone(0.0, tw, abs(yaw))
                    return self.send(0.0, tw, reason)
        else:
            clr_l, clr_c, clr_r = self.depth_clr
            clr_c_log = clr_c
            if tv > 0.0:
                if clr_c <= self.obs_stop_dist:
                    steer_dir = 1.0 if clr_l >= clr_r else -1.0
                    tw = self._compensate_angular_deadzone(0.0, steer_dir * self.min_inplace_w, 0.25)
                    return self.send(0.0, tw, 'OBS_STOP')
                elif clr_c < self.obs_slow_dist:
                    ratio = (clr_c - self.obs_stop_dist) / max(self.obs_slow_dist - self.obs_stop_dist, 0.05)
                    tv *= max(0.18, min(1.0, ratio))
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
