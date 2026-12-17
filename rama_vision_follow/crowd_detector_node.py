#!/usr/bin/env python3
"""Node ROS 2 Persepsi D435-Only: Deteksi Manusia + Crowd Tracking + Depth Obstacle Shield.

Publikasi:
  - /human_detection/target_pose            (PoseStamped, frame odom)
  - /human_detection/lock_status            (String: STATE:ID=<id>:crowd=<n>)
  - /human_detection/obstacle_clearance     (Vector3: x=left, y=center, z=right [m])
  - /human_detection/stats                  (String JSON: fps, infer_ms, backend, crowd, clearance)
  - /human_detection/marker                 (MarkerArray: seluruh track keramaian + target terkunci)
  - /human_detection/debug_image/compressed (CompressedImage JPEG)
"""
import json
import os
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Vector3
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from rama_vision_follow.crowd_tracker import CrowdTracker, compute_multipart_hist
from rama_vision_follow.depth_safety import DepthObstacleShield
from rama_vision_follow.detector_backend import YOLOv8PersonBackend
from rama_vision_follow.tf_utils import apply_transform, tf_to_matrix


class CrowdDetectorNode(Node):
    def __init__(self):
        super().__init__('crowd_detector')
        p = self.declare_parameter

        # Topik & frame
        self.color_topic = p('color_topic', '/camera/camera/color/image_raw').value
        self.depth_topic = p('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw').value
        self.info_topic = p('info_topic', '/camera/camera/color/camera_info').value
        self.base_frame = p('base_frame', 'base_footprint').value
        self.odom_frame = p('odom_frame', 'odom').value
        self.camera_frame_override = p('camera_frame', '').value

        # Model & akselerasi Jetson
        pkg_models = os.path.join(get_package_share_directory('rama_vision_follow'), 'models')
        onnx_path = p('onnx_path', os.path.join(pkg_models, 'yolov8n.onnx')).value
        engine_path = p('engine_path', os.path.join(pkg_models, 'yolov8n_fp16.engine')).value
        self.backend = YOLOv8PersonBackend(
            onnx_path=onnx_path,
            engine_path=engine_path,
            input_size=int(p('input_size', 416).value),
            conf_thresh=float(p('conf_threshold', 0.38).value),
            nms_thresh=float(p('nms_threshold', 0.45).value),
            use_tensorrt=bool(p('use_tensorrt', True).value),
            use_cuda=bool(p('use_cuda', True).value),
            num_threads=int(p('num_threads', 4).value),
        )

        # Jarak & geometri D435
        self.min_dist = float(p('min_distance', 0.35).value)
        self.max_dist = float(p('max_distance', 4.20).value)
        self.min_height = float(p('min_height', 0.25).value)
        self.max_height = float(p('max_height', 1.85).value)
        self.depth_scale = float(p('depth_scale', 1.0).value)
        self.depth_offset = float(p('depth_offset', 0.0).value)

        # Crowd Tracker & Depth Obstacle Shield
        self.tracker = CrowdTracker(
            lock_acquire_frames=int(p('lock_acquire_frames', 3).value),
            lock_timeout=float(p('lock_timeout', 4.0).value),
            predict_timeout=float(p('predict_timeout', 1.5).value),
            gate_base=float(p('spatial_gate_base', 0.80).value),
            gate_max=float(p('spatial_gate_max', 1.45).value),
            hist_min_sim=float(p('hist_min_similarity', 0.45).value),
            reid_min_sim=float(p('reid_min_similarity', 0.56).value),
            engage_max_dist=float(p('engage_max_dist', 2.80).value),
            engage_max_lat=float(p('engage_max_lat', 0.70).value),
            occlusion_iou=float(p('occlusion_iou', 0.15).value),
        )
        self.shield = DepthObstacleShield(
            min_range=float(p('obs_min_range', 0.28).value),
            max_range=float(p('obs_max_range', 3.00).value),
            min_height_z=float(p('obs_min_z', 0.22).value),
            max_height_z=float(p('obs_max_z', 1.50).value),
            stride=int(p('obs_stride', 8).value),
        )

        self.bridge = CvBridge()
        self.latest_depth = None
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

        self.pub_pose = self.create_publisher(PoseStamped, '/human_detection/target_pose', 10)
        self.pub_status = self.create_publisher(String, '/human_detection/lock_status', 10)
        self.pub_clearance = self.create_publisher(Vector3, '/human_detection/obstacle_clearance', 10)
        self.pub_stats = self.create_publisher(String, '/human_detection/stats', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/human_detection/marker', 10)
        self.pub_debug = self.create_publisher(CompressedImage, '/human_detection/debug_image/compressed', 1)
        self.create_service(Trigger, '/human_detection/reset_lock', self.reset_cb)

        self.get_logger().info(
            f'CrowdDetectorNode aktif | backend={self.backend.backend_name} | input={self.backend.input_size}'
        )

    def reset_cb(self, _req, res):
        self.tracker.reset_lock()
        res.success = True
        res.message = 'Target lock di-reset ke UNLOCKED.'
        return res

    def info_cb(self, msg: CameraInfo):
        if self.K is None:
            self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def depth_cb(self, msg: Image):
        try:
            if msg.encoding == '16UC1':
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, '16UC1').astype(np.float32) / 1000.0
            else:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi depth: {e}', throttle_duration_sec=5.0)

    def lookup(self, target: str, source: str, stamp):
        try:
            return tf_to_matrix(self.tf_buffer.lookup_transform(target, source, stamp, timeout=Duration(seconds=0.03)))
        except Exception:
            try:
                return tf_to_matrix(self.tf_buffer.lookup_transform(target, source, Time()))
            except Exception:
                return None

    def project_candidate(self, frame, box, T_odom_base):
        x, y, w, h = box
        dh, dw = self.latest_depth.shape[:2]
        fh, fw = frame.shape[:2]
        sx, sy = dw / float(fw), dh / float(fh)
        u1, u2 = int((x + 0.36 * w) * sx), int((x + 0.64 * w) * sx)
        v1, v2 = int((y + 0.22 * h) * sy), int((y + 0.55 * h) * sy)
        roi = self.latest_depth[max(0, v1):max(v1 + 2, v2), max(0, u1):max(u1 + 2, u2)]
        valid = roi[np.isfinite(roi) & (roi > self.min_dist) & (roi < self.max_dist)]
        if valid.size < 8:
            return None
        z = max(self.min_dist, float(np.percentile(valid, 20)) * self.depth_scale + self.depth_offset)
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
            'hist': compute_multipart_hist(frame, box),
        }

    def color_cb(self, msg: Image):
        if self.latest_depth is None or self.K is None:
            return
        if self.T_base_cam is None:
            self.cam_frame = self.camera_frame_override or msg.header.frame_id
            self.T_base_cam = self.lookup(self.base_frame, self.cam_frame, Time())
            if self.T_base_cam is None:
                self.get_logger().warn(f'Menunggu TF {self.base_frame} -> {self.cam_frame}', throttle_duration_sec=3.0)
                return

        T_odom_base = self.lookup(self.odom_frame, self.base_frame, Time.from_msg(msg.header.stamp))
        if T_odom_base is None:
            self.pub_status.publish(String(data='NO_ODOM:ID=0:crowd=0'))
            return

        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        now = time.monotonic()

        t0 = time.perf_counter()
        raw_dets = self.backend.detect_persons(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        cands = []
        for d in raw_dets:
            c = self.project_candidate(frame, d['box'], T_odom_base)
            if c is not None:
                c['conf'] = d['conf']
                cands.append(c)

        res = self.tracker.step(cands, now)
        state = res['state']
        tid = res['target_id']
        locked_tr = res['locked_track']

        # Evaluasi Depth Obstacle Shield (masking target terkunci)
        target_box = locked_tr.box if (locked_tr is not None and locked_tr.misses == 0) else None
        clr_l, clr_c, clr_r = self.shield.evaluate(
            self.latest_depth, self.K, self.T_base_cam, target_box=target_box, color_shape=frame.shape
        )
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
            ps.pose.orientation.w = 1.0
            self.pub_pose.publish(ps)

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
            'target_id': tid,
            'crowd': res['crowd_count'],
            'infer_ms': round(infer_ms, 1),
            'fps': round(self.fps, 1),
            'backend': self.backend.backend_name,
            'clr_l': round(clr_msg.x, 2),
            'clr_c': round(clr_msg.y, 2),
            'clr_r': round(clr_msg.z, 2),
        }
        if locked_tr is not None:
            stats['dist'] = round(locked_tr.rx, 3)
            stats['lat'] = round(locked_tr.ry, 3)
            stats['occluded'] = bool(locked_tr.occluded)
        self.pub_stats.publish(String(data=json.dumps(stats)))

        if self.pub_debug.get_subscription_count() > 0:
            self._publish_debug(frame, msg.header, res['tracks'], tid, state, infer_ms, clr_msg)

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
            if tr.track_id == target_id:
                m.color.r, m.color.g, m.color.b, m.color.a = (0.0, 1.0, 0.2, 0.75) if state == 'LOCKED' else (1.0, 0.65, 0.0, 0.65)
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = (0.65, 0.65, 0.75, 0.45)
            m.lifetime.nanosec = 350_000_000
            arr.markers.append(m)
        if arr.markers:
            self.pub_markers.publish(arr)

    def _publish_debug(self, frame, header, tracks, target_id, state, infer_ms, clr):
        for tr in tracks:
            if tr.misses > 0:
                continue
            x, y, w, h = tr.box
            if tr.track_id == target_id:
                col = (0, 255, 0) if state == 'LOCKED' else (0, 215, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), col, 3)
                occ = ' [OCC]' if tr.occluded else ''
                cv2.putText(
                    frame, f'{state} #{tr.track_id} {tr.rx:.2f}m{occ}',
                    (max(4, x), max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2
                )
            else:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (160, 160, 160), 1)
                cv2.putText(
                    frame, f'CROWD #{tr.track_id} {tr.rx:.2f}m',
                    (max(4, x), max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1
                )

        cv2.putText(
            frame,
            f'{state} | {self.backend.backend_name} | {infer_ms:.0f}ms ({self.fps:.1f}fps) | CLR L:{clr.x:.1f} C:{clr.y:.1f} R:{clr.z:.1f}',
            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2
        )
        ok, enc = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            out = CompressedImage()
            out.header, out.format, out.data = header, 'jpeg', enc.tobytes()
            self.pub_debug.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = CrowdDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
