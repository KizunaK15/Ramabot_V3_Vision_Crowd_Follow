#!/usr/bin/env python3
"""Node ROS 2 Persepsi RGB-D 30 Hz (Async YOLOv8n 192x320 + Depth-Gated KLT + Fast Lock/Re-ID).

Mempertahankan performa FPS tinggi (>24-30 FPS) dari arsitektur Dual-Rate 192x320 + KLT,
dipadukan dengan metode penguncian & pemulihan target langsung (UNLOCKED -> ACQUIRING -> LOCKED ->
PREDICT -> LOST) yang ditingkatkan kecepatan responsnya.
"""
import json
import os
import threading
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Vector3
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker, MarkerArray

from rama_vision_follow.crowd_tracker import CrowdTracker, compute_multipart_hist
from rama_vision_follow.depth_safety import DepthObstacleShield
from rama_vision_follow.detector_backend import YOLOv8PersonBackend
from rama_vision_follow.rgbd_klt_tracker import DepthGatedKLTTracker
from rama_vision_follow.tf_utils import apply_transform, tf_to_matrix


class CrowdDetectorNode(Node):
    def __init__(self):
        super().__init__('crowd_detector')
        p = self.declare_parameter

        self.color_topic = p('color_topic', '/camera/camera/color/image_raw').value
        self.depth_topic = p('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw').value
        self.info_topic = p('info_topic', '/camera/camera/color/camera_info').value
        self.base_frame = p('base_frame', 'base_footprint').value
        self.odom_frame = p('odom_frame', 'odom').value
        self.camera_frame_override = p('camera_frame', '').value

        pkg_models = os.path.join(get_package_share_directory('rama_vision_follow'), 'models')
        model_name = p('model_name', 'yolov8n_192x320.onnx').value
        default_onnx = os.path.join(pkg_models, model_name)
        if not os.path.exists(default_onnx):
            default_onnx = os.path.join(pkg_models, 'yolov8n.onnx')
        onnx_path = p('onnx_path', '').value or default_onnx
        engine_path = p('engine_path', os.path.join(pkg_models, 'yolov8n_fp16.engine')).value

        self.backend = YOLOv8PersonBackend(
            onnx_path=onnx_path,
            engine_path=engine_path,
            input_size=int(p('input_size', 320).value),
            input_height=int(p('input_height', 192).value),
            conf_thresh=float(p('conf_threshold', 0.30).value),
            nms_thresh=float(p('nms_threshold', 0.45).value),
            use_tensorrt=bool(p('use_tensorrt', True).value),
            use_cuda=bool(p('use_cuda', True).value),
            num_threads=int(p('num_threads', 2).value),
        )

        self.min_dist = float(p('min_distance', 0.45).value)
        self.max_dist = float(p('max_distance', 4.20).value)
        self.min_height = float(p('min_height', 0.25).value)
        self.max_height = float(p('max_height', 1.85).value)
        self.depth_scale = float(p('depth_scale', 1.0).value)
        self.depth_offset = float(p('depth_offset', 0.0).value)
        self.debug_max_hz = float(p('debug_max_hz', 20.0).value)
        self.shield_max_hz = float(p('shield_max_hz', 5.0).value)

        self.tracker = CrowdTracker(
            lock_acquire_frames=int(p('lock_acquire_frames', 2).value),
            lock_timeout=float(p('lock_timeout', 1.8).value),
            close_exit_timeout=float(p('close_exit_timeout', 1.0).value),
            predict_timeout=float(p('predict_timeout', 0.8).value),
            idle_release_timeout=float(p('idle_release_timeout', 8.0).value),
            handover_idle_timeout=float(p('handover_idle_timeout', 4.0).value),
            blocked_release_timeout=float(p('blocked_release_timeout', 5.0).value),
            idle_move_radius=float(p('idle_move_radius', 0.28).value),
            parked_zone_radius=float(p('parked_zone_radius', 0.45).value),
            max_lock_distance=float(p('max_lock_distance', 3.70).value),
            gate_base=float(p('spatial_gate_base', 0.85).value),
            gate_max=float(p('spatial_gate_max', 1.60).value),
            hist_min_sim=float(p('hist_min_similarity', 0.44).value),
            reid_min_sim=float(p('reid_min_similarity', 0.56).value),
            engage_max_dist=float(p('engage_max_dist', 2.85).value),
            engage_max_lat=float(p('engage_max_lat', 0.75).value),
            occlusion_iou=float(p('occlusion_iou', 0.15).value),
        )
        self.klt = DepthGatedKLTTracker(
            max_corners=int(p('klt_max_corners', 28).value),
            depth_gate_m=float(p('klt_depth_gate_m', 0.34).value),
            max_coast_frames=int(p('klt_max_coast_frames', 7).value),
        )
        self.shield = DepthObstacleShield(
            min_range=float(p('obs_min_range', 0.28).value),
            max_range=float(p('obs_max_range', 3.00).value),
            min_height_z=float(p('obs_min_z', 0.22).value),
            max_height_z=float(p('obs_max_z', 1.50).value),
            stride=int(p('obs_stride', 8).value),
        )

        self.bridge = CvBridge()
        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cnn_lock = threading.Lock()
        self._debug_lock = threading.Lock()
        self._track_event = threading.Event()
        self._cnn_event = threading.Event()
        self._debug_event = threading.Event()
        self._running = True

        self._raw_color_msg = None
        self._raw_depth_msg = None
        self._cnn_input_frame = None
        self._cnn_input_seq = 0
        self._frame_seq = 0
        self._debug_frame = None
        self._debug_header = None

        self._pending_cnn_dets = None
        self._infer_ms = 0.0
        self._cnn_fps = 0.0
        self._cnn_n = 0
        self._cnn_t = time.monotonic()

        self._follower_state = 'IDLE'
        self._lidar_clr = None
        self._last_debug_t = 0.0
        self._last_shield_t = 0.0
        self._cached_clr = (9.99, 9.99, 9.99)
        self._cached_depth_arr = None
        self._cached_depth_id = None

        self.K = None
        self.T_base_cam = None
        self.cam_frame = None
        self.fps_t = time.monotonic()
        self.fps_n = 0
        self.fps = 0.0

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, self.color_topic, self.color_cb, qos)
        self.create_subscription(Image, self.depth_topic, self.depth_cb, qos)
        self.create_subscription(CameraInfo, self.info_topic, self.info_cb, qos)
        self.create_subscription(String, '/follower/state', self._fstate_cb, 10)
        self.create_subscription(Vector3, '/follower/lidar_clearance', self._lclr_cb, 10)

        self.pub_pose = self.create_publisher(PoseStamped, '/human_detection/target_pose', 10)
        self.pub_kin = self.create_publisher(Vector3, '/human_detection/target_kinematics', 10)
        self.pub_status = self.create_publisher(String, '/human_detection/lock_status', 10)
        self.pub_clearance = self.create_publisher(Vector3, '/human_detection/obstacle_clearance', 10)
        self.pub_stats = self.create_publisher(String, '/human_detection/stats', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/human_detection/marker', 10)
        self.pub_debug = self.create_publisher(CompressedImage, '/human_detection/debug_image/compressed', 1)

        self.create_service(Trigger, '/human_detection/reset_lock', self.reset_cb)
        self.create_service(Trigger, '/human_detection/release_target', self.release_cb)
        self.create_service(Trigger, '/human_detection/lock_target', self.lock_target_cb)
        self.create_service(SetBool, '/human_detection/set_auto_lock', self.auto_lock_cb)
        self.add_on_set_parameters_callback(self._on_params_changed)

        self._cnn_thread = threading.Thread(target=self._cnn_worker_loop, daemon=True)
        self._track_thread = threading.Thread(target=self._track_worker_loop, daemon=True)
        self._debug_thread = threading.Thread(target=self._debug_encode_worker_loop, daemon=True)
        self._cnn_thread.start()
        self._track_thread.start()
        self._debug_thread.start()

        self.get_logger().info(
            f'CrowdDetectorNode 30Hz High-Response aktif | backend={self.backend.backend_name}'
        )

    def stop_worker(self):
        self._running = False
        self._track_event.set()
        self._cnn_event.set()
        self._debug_event.set()
        for th in (self._track_thread, self._cnn_thread, self._debug_thread):
            if th.is_alive():
                th.join(timeout=1.0)

    def reset_cb(self, _req, res):
        with self._state_lock:
            self.tracker.reset_lock(time.monotonic())
            self.klt.clear()
        res.success = True
        res.message = 'Target lock di-reset ke UNLOCKED.'
        return res

    def release_cb(self, _req, res):
        with self._state_lock:
            self.tracker.release_to_standby()
            self.klt.clear()
        res.success = True
        res.message = 'Target dilepas (auto-lock dimatikan sementara hingga lock_target / reset_lock dipanggil).'
        return res

    def lock_target_cb(self, _req, res):
        with self._state_lock:
            ok, msg = self.tracker.lock_or_switch_target(time.monotonic())
            self.klt.clear()
        res.success = ok
        res.message = msg
        return res

    def auto_lock_cb(self, req: SetBool.Request, res: SetBool.Response):
        with self._state_lock:
            self.tracker.set_auto_engage(req.data)
            if not req.data:
                self.klt.clear()
        res.success = True
        res.message = f'Auto-lock={"AKTIF" if req.data else "NONAKTIF"}'
        return res

    def _on_params_changed(self, params):
        with self._state_lock:
            for prm in params:
                n, v = prm.name, prm.value
                if n == 'idle_release_timeout':
                    self.tracker.idle_release_timeout = max(0.0, float(v))
                elif n == 'handover_idle_timeout':
                    self.tracker.handover_idle_timeout = max(0.0, float(v))
                elif n == 'blocked_release_timeout':
                    self.tracker.blocked_release_timeout = max(0.0, float(v))
                elif n == 'lock_timeout':
                    self.tracker.lock_timeout = max(0.5, float(v))
                elif n == 'engage_max_dist':
                    self.tracker.engage_max_dist = max(0.8, float(v))
                elif n == 'min_distance':
                    self.min_dist = max(0.30, float(v))
        return SetParametersResult(successful=True)

    def info_cb(self, msg: CameraInfo):
        if self.K is None:
            self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _fstate_cb(self, msg: String):
        self._follower_state = msg.data

    def _lclr_cb(self, msg: Vector3):
        self._lidar_clr = (float(msg.x), float(msg.y), float(msg.z))

    def depth_cb(self, msg: Image):
        with self._frame_lock:
            self._raw_depth_msg = msg

    def color_cb(self, msg: Image):
        with self._frame_lock:
            self._raw_color_msg = msg
            self._frame_seq += 1
        self._track_event.set()

    def _decode_depth(self, depth_msg: Image):
        """Zero-copy uint16 view (0.005 ms, tanpa alokasi float32 424x240 penuh) + cache per pesan."""
        msg_id = id(depth_msg)
        if msg_id == self._cached_depth_id and self._cached_depth_arr is not None:
            return self._cached_depth_arr
        try:
            if depth_msg.encoding == '16UC1':
                arr = np.frombuffer(depth_msg.data, dtype=np.uint16).reshape(depth_msg.height, depth_msg.width)
            else:
                arr = self.bridge.imgmsg_to_cv2(depth_msg, '32FC1')
            self._cached_depth_id = msg_id
            self._cached_depth_arr = arr
            return arr
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi depth: {e}', throttle_duration_sec=5.0)
            return None

    def lookup(self, target: str, source: str, stamp):
        try:
            if self.tf_buffer.can_transform(target, source, stamp, timeout=Duration(seconds=0.002)):
                return tf_to_matrix(self.tf_buffer.lookup_transform(target, source, stamp))
        except Exception:
            pass
        try:
            return tf_to_matrix(self.tf_buffer.lookup_transform(target, source, Time()))
        except Exception:
            return None

    def project_candidate(self, frame, depth_m, box, T_odom_base, with_hist: bool = True):
        x, y, w, h = box
        dh, dw = depth_m.shape[:2]
        fh, fw = frame.shape[:2]
        sx, sy = dw / float(fw), dh / float(fh)
        u1, u2 = int((x + 0.35 * w) * sx), int((x + 0.65 * w) * sx)
        v1, v2 = int((y + 0.22 * h) * sy), int((y + 0.56 * h) * sy)
        roi_raw = depth_m[max(0, v1):max(v1 + 2, v2), max(0, u1):max(u1 + 2, u2)]
        roi = roi_raw.astype(np.float32) * 0.001 if depth_m.dtype == np.uint16 else roi_raw
        valid = roi[np.isfinite(roi) & (roi > self.min_dist) & (roi < self.max_dist)]
        if valid.size < 6:
            return None
        z = max(self.min_dist, float(np.percentile(valid, 22)) * self.depth_scale + self.depth_offset)
        fx, fy, cx, cy = self.K
        u, v = x + 0.5 * w, y + 0.5 * h
        p_cam = ((u - cx) * z / fx, (v - cy) * z / fy, z)
        rx, ry, rz = apply_transform(self.T_base_cam, p_cam)
        if not (self.min_dist <= rx <= self.max_dist and self.min_height <= rz <= self.max_height):
            return None
        ox, oy, _ = apply_transform(T_odom_base, (rx, ry, 0.0))
        return {
            'box': box,
            'rx': rx,
            'ry': ry,
            'rz': rz,
            'odom': (ox, oy),
            'roi': (int(u1 / sx), int(v1 / sy), int(u2 / sx), int(v2 / sy)),
            'hist': compute_multipart_hist(frame, box) if with_hist else None,
        }

    def _cnn_worker_loop(self):
        last_seq = -1
        while self._running and rclpy.ok():
            if not self._cnn_event.wait(timeout=0.2):
                continue
            self._cnn_event.clear()

            with self._cnn_lock:
                frame = self._cnn_input_frame
                seq = self._cnn_input_seq
            if frame is None or seq == last_seq:
                continue
            last_seq = seq

            t0 = time.perf_counter()
            raw_dets = self.backend.detect_persons(frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            now = time.monotonic()
            self._cnn_n += 1
            if now - self._cnn_t >= 1.0:
                self._cnn_fps = self._cnn_n / (now - self._cnn_t)
                self._cnn_n = 0
                self._cnn_t = now

            with self._cnn_lock:
                self._pending_cnn_dets = raw_dets
                self._infer_ms = dt_ms

    def _track_worker_loop(self):
        while self._running and rclpy.ok():
            if not self._track_event.wait(timeout=0.2):
                continue
            self._track_event.clear()

            with self._frame_lock:
                msg = self._raw_color_msg
                depth_msg = self._raw_depth_msg
                seq = self._frame_seq
                self._raw_color_msg = None

            if msg is None or depth_msg is None or self.K is None:
                continue

            if self.T_base_cam is None:
                self.cam_frame = self.camera_frame_override or msg.header.frame_id
                self.T_base_cam = self.lookup(self.base_frame, self.cam_frame, Time())
                if self.T_base_cam is None:
                    self.get_logger().warn(f'Menunggu TF {self.base_frame} -> {self.cam_frame}', throttle_duration_sec=3.0)
                    continue

            T_odom_base = self.lookup(self.odom_frame, self.base_frame, Time.from_msg(msg.header.stamp))
            if T_odom_base is None:
                self.pub_status.publish(String(data='NO_ODOM:ID=0:crowd=0'))
                continue

            depth_m = self._decode_depth(depth_msg)
            if depth_m is None:
                continue

            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            now = time.monotonic()

            with self._cnn_lock:
                self._cnn_input_frame = frame
                self._cnn_input_seq = seq
                cnn_dets = self._pending_cnn_dets
                self._pending_cnn_dets = None
                infer_ms = self._infer_ms
                cnn_fps = self._cnn_fps
            self._cnn_event.set()

            is_blocked = self._follower_state in ('LIDAR_STOP', 'OBS_STOP')
            with self._state_lock:
                if cnn_dets is not None:
                    cands = []
                    for d in cnn_dets:
                        c = self.project_candidate(frame, depth_m, d['box'], T_odom_base, with_hist=True)
                        if c is not None:
                            c['conf'] = d['conf']
                            cands.append(c)
                    res = self.tracker.step(cands, now, is_path_blocked=is_blocked)
                    ltr = res['locked_track']
                    if res['state'] == 'LOCKED' and ltr is not None and ltr.misses == 0 and not ltr.occluded:
                        self.klt.init_or_refresh(gray, depth_m, ltr.box, ltr.rx)
                    elif res['state'] not in ('LOCKED', 'PREDICT'):
                        self.klt.clear()
                else:
                    klt_cand = None
                    if self.tracker.lock_state == 'LOCKED':
                        klt_box = self.klt.step(gray, depth_m)
                        if klt_box is not None:
                            klt_cand = self.project_candidate(frame, depth_m, klt_box, T_odom_base, with_hist=False)
                    res = self.tracker.step_klt_only(klt_cand, now, is_path_blocked=is_blocked)

            state = res['state']
            tid = res['target_id']
            locked_tr = res['locked_track']

            target_box = locked_tr.box if (locked_tr is not None and locked_tr.misses <= 3) else None
            if (now - self._last_shield_t) >= (1.0 / max(self.shield_max_hz, 1.0)):
                self._last_shield_t = now
                self._cached_clr = self.shield.evaluate(
                    depth_m, self.K, self.T_base_cam, target_box=target_box, color_shape=frame.shape
                )
            clr_l, clr_c, clr_r = self._cached_clr
            clr_msg = Vector3()
            clr_msg.x = float(min(clr_l, 9.99))
            clr_msg.y = float(min(clr_c, 9.99))
            clr_msg.z = float(min(clr_r, 9.99))
            self.pub_clearance.publish(clr_msg)

            if res['target_xy'] is not None:
                ps = PoseStamped()
                ps.header.stamp = msg.header.stamp
                ps.header.frame_id = self.odom_frame
                ps.pose.position.x = float(res['target_xy'][0])
                ps.pose.position.y = float(res['target_xy'][1])
                # z = +1.0 (aktif mengikuti), z = -1.0 (LOST: hanya hadapkan kamera v=0 ke arah keluar target)
                ps.pose.position.z = -1.0 if res['look_only'] else 1.0
                ps.pose.orientation.w = 1.0
                self.pub_pose.publish(ps)

            kin = Vector3()
            kin.x = float(res['target_vel'][0])
            kin.y = float(res['target_vel'][1])
            kin.z = 0.0
            self.pub_kin.publish(kin)

            self.pub_status.publish(String(data=f'{state}:ID={tid}:crowd={res["crowd_count"]}'))
            self._publish_markers(msg.header.stamp, res['tracks'], tid, state)

            self.fps_n += 1
            if now - self.fps_t >= 1.0:
                self.fps = self.fps_n / (now - self.fps_t)
                self.fps_n = 0
                self.fps_t = now

            stats = {
                't': round(time.time(), 3),
                'state': state,
                'motion': self._follower_state,
                'target_id': tid,
                'crowd': res['crowd_count'],
                'event': res['last_event'],
                'idle_s': round(res['idle_s'], 1),
                'fps': round(self.fps, 1),
                'cnn_fps': round(cnn_fps, 1),
                'infer_ms': round(infer_ms, 1),
                'backend': self.backend.backend_name,
                'clr_c': round(clr_msg.y, 2),
            }
            if self._lidar_clr is not None:
                stats['lidar_l'] = round(self._lidar_clr[0], 2)
                stats['lidar_c'] = round(self._lidar_clr[1], 2)
                stats['lidar_r'] = round(self._lidar_clr[2], 2)
            if locked_tr is not None and state == 'LOCKED':
                stats['dist'] = round(locked_tr.rx, 3)
                stats['lat'] = round(locked_tr.ry, 3)
                stats['occluded'] = bool(locked_tr.occluded)
            self.pub_stats.publish(String(data=json.dumps(stats)))

            if self.pub_debug.get_subscription_count() > 0 and (now - self._last_debug_t) >= (1.0 / self.debug_max_hz):
                self._last_debug_t = now
                self._publish_debug(frame, msg.header, res, tid, state, infer_ms, clr_msg)

    def _publish_markers(self, stamp, tracks, target_id, state):
        arr = MarkerArray()
        for tr in tracks:
            if tr.misses > 3:
                continue
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = self.odom_frame
            m.ns = 'crowd_tracks'
            m.id = int(tr.track_id)
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = tr.pos_odom[0], tr.pos_odom[1], 0.85
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.45
            m.scale.z = 1.70
            if tr.track_id == target_id and state == 'LOCKED':
                m.color.r, m.color.g, m.color.b, m.color.a = (0.0, 1.0, 0.25, 0.78)
            elif tr.track_id == target_id:
                m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.65, 0.0, 0.68)
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = (0.65, 0.65, 0.75, 0.45)
            m.lifetime.nanosec = 300_000_000
            arr.markers.append(m)
        if arr.markers:
            self.pub_markers.publish(arr)

    def _publish_debug(self, frame, header, res, target_id, state, infer_ms, clr):
        frame = frame.copy()
        tracks = res['tracks']
        parked_ids = res['parked_ids']
        idle_s = res['idle_s']
        blocked_s = res['blocked_s']
        idle_lim = self.tracker.idle_release_timeout
        blk_lim = self.tracker.blocked_release_timeout

        for tr in tracks:
            if tr.misses > 0:
                continue
            x, y, w, h = tr.box
            if tr.track_id == target_id and state in ('LOCKED', 'ACQUIRING'):
                col = (0, 255, 0) if state == 'LOCKED' else (0, 215, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), col, 3)
                tag = ''
                if tr.occluded:
                    tag += ' [OCC]'
                if blocked_s >= 1.0 and blk_lim > 0:
                    tag += f' [BLK {blocked_s:.0f}/{blk_lim:.0f}s]'
                elif idle_s >= 2.0 and idle_lim > 0:
                    tag += f' [IDLE {idle_s:.0f}/{idle_lim:.0f}s]'
                cv2.putText(
                    frame, f'{state} #{tr.track_id} {tr.rx:.2f}m{tag}',
                    (max(4, x), max(46, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2
                )
            elif tr.track_id in parked_ids:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 140, 90), 1)
                cv2.putText(
                    frame, f'PARKED #{tr.track_id} {tr.rx:.2f}m',
                    (max(4, x), max(46, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 175, 115), 1
                )
            else:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (160, 160, 160), 1)
                cv2.putText(
                    frame, f'CROWD #{tr.track_id} {tr.rx:.2f}m',
                    (max(4, x), max(46, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 190, 190), 1
                )

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (15, 20, 28), -1)
        cv2.putText(
            frame,
            f'{state} ID:{target_id} [{self._follower_state}] | {self.fps:.1f} FPS (CNN {infer_ms:.0f}ms)',
            (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA
        )
        if self._lidar_clr is not None:
            l_txt = f'2D LIDAR [m] L:{self._lidar_clr[0]:.2f} C:{self._lidar_clr[1]:.2f} R:{self._lidar_clr[2]:.2f}'
            l_col = (0, 165, 255) if 'LIDAR_' in self._follower_state else (120, 255, 180)
        else:
            l_txt = f'D435 CLR [m] L:{clr.x:.2f} C:{clr.y:.2f} R:{clr.z:.2f}'
            l_col = (120, 230, 255)
        cv2.putText(
            frame, l_txt,
            (6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.40, l_col, 1, cv2.LINE_AA
        )

        with self._debug_lock:
            self._debug_frame = frame
            self._debug_header = header
            self._debug_event.set()

    def _debug_encode_worker_loop(self):
        while self._running and rclpy.ok():
            self._debug_event.wait()
            if not self._running or not rclpy.ok():
                break
            with self._debug_lock:
                frame = self._debug_frame
                header = self._debug_header
                self._debug_frame = None
                self._debug_header = None
                self._debug_event.clear()
            if frame is None:
                continue

            ok, enc = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if ok:
                out = CompressedImage()
                out.header, out.format, out.data = header, 'jpeg', enc.tobytes()
                self.pub_debug.publish(out)
            else:
                self.get_logger().warn('Gagal meng-encode debug image.', throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = CrowdDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_worker()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
