#!/usr/bin/env python3
"""Kendali Pengikut Manusia 30 Hz Respons Tinggi + 2D LiDAR Obstacle Avoidance.

Karakteristik Respons Cepat & Prediktif:
  1. Loop kendali 30 Hz sinkron dengan kamera D435 30 FPS + filter EMA latensi rendah (alpha=0.70,
     menghilangkan jeda median filter ~200 ms).
  2. Akselerasi responsif & pengereman asimetris tajam (accel 1.15 m/s^2, decel 1.90 m/s^2) ditambah
     velocity feedforward Kalman & kompensasi deadzone rotasi M5Stack (min_inplace_angular_vel=0.96).
  3. Perilaku LOST bersih tanpa maju buta / sapuan bolak-balik: robot berhenti maju seketika (v=0)
     dan hanya menoleh satu kali menghadap titik keluar terakhir target di frame odom (berhenti
     memutar begitu menghadap titik tersebut), siap Re-ID 1-frame instan atau reset bersih ke UNLOCKED.
"""
import math

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from rcl_interfaces.msg import SetParametersResult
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

        self.d_ref = float(p('standoff_distance', 1.35).value)
        self.d_stop = float(p('emergency_stop_dist', 0.95).value)
        self.db_d = float(p('distance_deadband', 0.09).value)
        self.db_yaw = float(p('yaw_deadband', 0.07).value)
        self.ema_alpha = float(p('filter_alpha', 0.65).value)

        self.kv = float(p('kp_linear', 0.75).value)
        self.kff = float(p('k_feedforward', 0.62).value)
        self.kw = float(p('kp_angular', 1.45).value)
        self.kdw = float(p('kd_angular', 0.18).value)
        self.v_max = float(p('max_linear_vel', 0.48).value)
        self.v_rev = float(p('max_reverse_vel', 0.0).value)
        self.w_max = float(p('max_angular_vel', 1.30).value)
        self.min_inplace_w = float(p('min_inplace_angular_vel', 0.18).value)

        self.a_v_up = float(p('max_linear_accel', 1.05).value)
        self.a_v_dn = float(p('max_linear_decel', 1.95).value)
        self.a_w_up = float(p('max_angular_accel', 3.20).value)
        self.a_w_dn = float(p('max_angular_decel', 4.50).value)

        self.obs_stop_dist = float(p('obs_stop_dist', 0.78).value)
        self.obs_slow_dist = float(p('obs_slow_dist', 1.40).value)
        self.obs_avoid_gain = float(p('obs_avoid_gain', 0.55).value)

        self.lidar_avoid = LidarObstacleAvoidance(
            min_range=float(p('lidar_min_range', 0.16).value),
            max_range=float(p('lidar_max_range', 3.40).value),
            body_half_x=float(p('body_half_x', 0.310).value),
            body_half_y=float(p('body_half_y', 0.270).value),
            corridor_half_width=float(p('corridor_half_width', 0.35).value),
            obs_stop_dist=self.obs_stop_dist,
            obs_slow_dist=self.obs_slow_dist,
            side_pinch_dist=float(p('side_pinch_dist', 0.37).value),
            mask_radius_long=float(p('target_mask_long', 0.55).value),
            mask_radius_lat=float(p('target_mask_lat', 0.40).value),
            max_fov_deflection=float(p('max_fov_deflection', 0.50).value),
        )

        self.timeout = float(p('target_timeout', 0.75).value)
        self.rate = float(p('rate', 30.0).value)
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
        self.v_rad_filt = 0.0
        self._d_ema = None
        self._y_ema = None
        self._prev_yaw = None

        self.latest_scan = None
        self.last_scan_rx = None
        self.T_base_laser = None
        self.status = 'UNLOCKED'
        self.depth_clr = (9.99, 9.99, 9.99)
        self.v = 0.0
        self.w = 0.0
        self.dt = 1.0 / self.rate

        self.add_on_set_parameters_callback(self._on_params_changed)
        self.create_timer(self.dt, self.loop)
        self.get_logger().info(
            f'SafeFollowerNode High-Response aktif @ {self.rate:.0f} Hz | '
            f'standoff={self.d_ref}m (estop={self.d_stop}m) | lidar_stop={self.obs_stop_dist}m (slow={self.obs_slow_dist}m)'
        )

    def _on_params_changed(self, params):
        for prm in params:
            n, v = prm.name, prm.value
            if n == 'standoff_distance':
                self.d_ref = max(0.75, float(v))
            elif n == 'emergency_stop_dist':
                self.d_stop = max(0.50, float(v))
            elif n == 'obs_stop_dist':
                self.obs_stop_dist = max(0.42, float(v))
                self.lidar_avoid.obs_stop_dist = self.obs_stop_dist
            elif n == 'obs_slow_dist':
                self.obs_slow_dist = max(self.obs_stop_dist + 0.15, float(v))
                self.lidar_avoid.obs_slow_dist = self.obs_slow_dist
            elif n == 'corridor_half_width':
                self.lidar_avoid.corridor_half_width = max(0.27, float(v))
            elif n == 'side_pinch_dist':
                self.lidar_avoid.side_pinch_dist = max(0.28, float(v))
            elif n == 'max_linear_vel':
                self.v_max = max(0.10, min(0.68, float(v)))
            elif n == 'enabled':
                self.enabled = bool(v)
        return SetParametersResult(successful=True)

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
        """Pastikan perintah putar di tempat melewati ambang 0.02 rad/s M5Stack tanpa memicu osilasi bang-bang."""
        if abs(tv) >= 0.04 or abs(tw) < 1e-3 or yaw_err_abs <= self.db_yaw:
            return tw
        sgn = 1.0 if tw > 0.0 else -1.0
        return sgn * max(abs(tw), self.min_inplace_w)

    def _publish_lidar_clearance(self, sec: dict):
        msg = Vector3()
        msg.x = float(min(sec.get('left', 9.99), 9.99))
        msg.y = float(min(sec.get('center', 9.99), 9.99))
        msg.z = float(min(sec.get('right', 9.99), 9.99))
        self.pub_lidar_clr.publish(msg)

    def _reset_filters(self):
        self._d_ema = None
        self._y_ema = None
        self._prev_yaw = None
        self.v_rad_filt = 0.0

    def send(self, tv: float, tw: float, reason: str):
        # Slew-rate asimetris: pengereman jauh lebih responsif daripada akselerasi
        av = self.a_v_dn if abs(tv) < abs(self.v) else self.a_v_up
        aw = self.a_w_dn if (abs(tw) < abs(self.w) or (tw * self.w < 0.0)) else self.a_w_up
        self.v += max(-av * self.dt, min(av * self.dt, tv - self.v))
        self.w += max(-aw * self.dt, min(aw * self.dt, tw - self.w))
        if reason in ('ESTOP', 'OBS_STOP', 'LIDAR_STOP', 'DISABLED', 'LOST_HOLD'):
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
            self._reset_filters()
            return self.send(0.0, 0.0, 'DISABLED')

        # Saat LOST: berhenti maju seketika (v=0), cukup menoleh satu kali ke arah titik keluar terakhir di odom
        if self.status == 'LOST':
            self._reset_filters()
            if xy is not None and math.hypot(*xy) > 0.35 and (self.target is not None and self.target.pose.position.z < 0.0):
                yaw_look = max(-0.85, min(0.85, math.atan2(xy[1], xy[0])))
                if abs(yaw_look) > self.db_yaw:
                    tw_look = max(-self.w_max, min(self.w_max, self.kw * yaw_look))
                    tw_look = self._compensate_angular_deadzone(0.0, tw_look, abs(yaw_look))
                    if tw_look > 0.0 and sec.get('pinch_l', 9.99) < self.lidar_avoid.side_pinch_dist:
                        tw_look = 0.0
                    elif tw_look < 0.0 and sec.get('pinch_r', 9.99) < self.lidar_avoid.side_pinch_dist:
                        tw_look = 0.0
                    return self.send(0.0, tw_look, 'LOST_HOLD')
            return self.send(0.0, 0.0, 'WAIT_LOST')

        if self.status not in ('LOCKED', 'PREDICT'):
            self._reset_filters()
            return self.send(0.0, 0.0, f'WAIT_{self.status}')

        if self.last_rx is None or (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            return self.send(0.0, 0.0, 'STALE')
        if xy is None:
            return self.send(0.0, 0.0, 'NO_TF')

        # 1. Filter EMA Latensi Rendah + Velocity Feedforward dari Kamera D435
        raw_d = math.hypot(*xy)
        raw_y = math.atan2(xy[1], xy[0])
        if self._d_ema is None:
            self._d_ema, self._y_ema = raw_d, raw_y
        else:
            a = self.ema_alpha
            self._d_ema = a * raw_d + (1.0 - a) * self._d_ema
            dy = math.atan2(math.sin(raw_y - self._y_ema), math.cos(raw_y - self._y_ema))
            self._y_ema = math.atan2(math.sin(self._y_ema + a * dy), math.cos(self._y_ema + a * dy))

        dist = self._d_ema
        yaw = self._y_ema
        dyaw_dt = 0.0
        if self._prev_yaw is not None:
            diff_y = math.atan2(math.sin(yaw - self._prev_yaw), math.cos(yaw - self._prev_yaw))
            dyaw_dt = max(-4.0, min(4.0, diff_y / self.dt))
        self._prev_yaw = yaw

        v_rad = (xy[0] * v_base[0] + xy[1] * v_base[1]) / max(raw_d, 0.30)
        self.v_rad_filt = 0.55 * self.v_rad_filt + 0.45 * max(-0.25, min(0.65, v_rad))

        if abs(yaw) <= self.db_yaw:
            tw = 0.0
        else:
            tw = max(-self.w_max, min(self.w_max, self.kw * yaw + self.kdw * dyaw_dt))
        if dist < self.d_stop:
            tw = self._compensate_angular_deadzone(0.0, tw, abs(yaw))
            return self.send(0.0, tw, 'ESTOP')

        err = dist - self.d_ref
        if abs(err) <= self.db_d and self.v_rad_filt < 0.07:
            tv = 0.0
        elif err > -self.db_d:
            v_des = self.kv * max(0.0, err) + self.kff * max(0.0, self.v_rad_filt)
            tv = min(self.v_max, v_des * max(0.28, math.cos(min(abs(yaw), math.pi / 2.0))))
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
