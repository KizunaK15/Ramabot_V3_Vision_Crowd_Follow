#!/usr/bin/env python3
"""Kendali Pengikut Manusia 20 Hz D435-Only dengan Depth Reactive Avoidance.

Masukan:
  - /human_detection/target_pose        (PoseStamped, frame odom)
  - /human_detection/lock_status        (String)
  - /human_detection/obstacle_clearance (Vector3: x=left, y=center, z=right [m])
Keluaran:
  - /cmd_vel                            (Twist, slew-rate limited)
  - /follower/state                     (String)
"""
import math
from collections import deque

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String

from rama_vision_follow.tf_utils import apply_transform, tf_to_matrix


class SafeFollowerNode(Node):
    def __init__(self):
        super().__init__('safe_follower')
        p = self.declare_parameter

        self.base_frame = p('base_frame', 'base_footprint').value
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

        # D435-Only Depth Reactive Safety
        self.obs_stop_dist = float(p('obs_stop_dist', 0.55).value)
        self.obs_slow_dist = float(p('obs_slow_dist', 1.05).value)
        self.obs_avoid_gain = float(p('obs_avoid_gain', 0.45).value)

        self.timeout = float(p('target_timeout', 0.80).value)
        self.rate = float(p('rate', 20.0).value)
        self.enabled = bool(p('enabled', True).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_subscription(PoseStamped, '/human_detection/target_pose', self.target_cb, 10)
        self.create_subscription(String, '/human_detection/lock_status', self.status_cb, 10)
        self.create_subscription(Vector3, '/human_detection/obstacle_clearance', self.clr_cb, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_state = self.create_publisher(String, '/follower/state', 10)

        self.target = None
        self.last_rx = None
        self.status = 'UNLOCKED'
        self.clr = (9.99, 9.99, 9.99)
        self.d_hist = deque(maxlen=5)
        self.y_hist = deque(maxlen=3)
        self.v = 0.0
        self.w = 0.0
        self.dt = 1.0 / self.rate

        self.create_timer(self.dt, self.loop)
        self.get_logger().info(
            f'SafeFollowerNode aktif @ {self.rate:.0f} Hz | standoff={self.d_ref} m | obs_stop={self.obs_stop_dist} m'
        )

    def target_cb(self, msg: PoseStamped):
        self.target = msg
        self.last_rx = self.get_clock().now()

    def status_cb(self, msg: String):
        self.status = msg.data.split(':', 1)[0]

    def clr_cb(self, msg: Vector3):
        self.clr = (float(msg.x), float(msg.y), float(msg.z))

    def target_in_base(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.target.header.frame_id, Time())
        except Exception:
            return None
        x, y, _ = apply_transform(tf_to_matrix(tf), (self.target.pose.position.x, self.target.pose.position.y, 0.0))
        return x, y

    def send(self, tv: float, tw: float, reason: str):
        self.v += max(-self.a_v * self.dt, min(self.a_v * self.dt, tv - self.v))
        self.w += max(-self.a_w * self.dt, min(self.a_w * self.dt, tw - self.w))
        if reason in ('ESTOP', 'OBS_STOP'):
            self.v = 0.0
        cmd = Twist()
        cmd.linear.x = float(self.v)
        cmd.angular.z = float(self.w)
        self.pub_cmd.publish(cmd)
        self.pub_state.publish(String(data=reason))

    def loop(self):
        now = self.get_clock().now()
        if not self.enabled:
            return self.send(0.0, 0.0, 'DISABLED')
        if self.status not in ('LOCKED', 'PREDICT'):
            self.d_hist.clear()
            self.y_hist.clear()
            return self.send(0.0, 0.0, f'WAIT_{self.status}')
        if self.last_rx is None or (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            return self.send(0.0, 0.0, 'STALE')

        xy = self.target_in_base()
        if xy is None:
            return self.send(0.0, 0.0, 'NO_TF')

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

        # D435-Only Depth Reactive Shield (lintasan depan terhadap rintangan non-target)
        clr_l, clr_c, clr_r = self.clr
        reason = self.status
        if tv > 0.0:
            if clr_c <= self.obs_stop_dist:
                # Berhenti maju, belok halus ke sisi dengan clearance lebih lapang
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
            f'[{reason}] d={dist:.2f}m yaw={math.degrees(yaw):.0f}deg clrC={clr_c:.2f}m v={self.v:.2f} w={self.w:.2f}',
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
