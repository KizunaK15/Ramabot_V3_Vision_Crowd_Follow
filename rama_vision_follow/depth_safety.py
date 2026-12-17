"""D435-Only 3-Zone Depth Obstacle Shield (< 2 ms via NumPy vectorized sampling).

Menghitung jarak bebas rintangan non-target pada zona Kiri, Tengah, dan Kanan
langsung dari aligned_depth D435, sambil mem-masking bounding box target manusia
agar target yang sedang diikuti tidak memicu pengereman palsu.
"""
import numpy as np


class DepthObstacleShield:
    def __init__(
        self,
        min_range: float = 0.28,
        max_range: float = 3.00,
        min_height_z: float = 0.22,
        max_height_z: float = 1.50,
        stride: int = 8,
    ):
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self.min_z = float(min_height_z)
        self.max_z = float(max_height_z)
        self.stride = int(stride)

    def evaluate(
        self,
        depth_m: np.ndarray,
        intrinsics: tuple,
        T_base_cam: np.ndarray,
        target_box=None,
        color_shape=None,
    ) -> tuple:
        """Kembalikan (left_clear_m, center_clear_m, right_clear_m) dalam meter."""
        if depth_m is None or intrinsics is None or T_base_cam is None:
            return (float('inf'), float('inf'), float('inf'))

        dh, dw = depth_m.shape[:2]
        fx, fy, cx, cy = intrinsics

        # Downsample grid terlebih dahulu baru konversi ke meter (<0.4 ms, zero full-frame float allocation!)
        vs = np.arange(0, dh, self.stride)
        us = np.arange(0, dw, self.stride)
        uu, vv = np.meshgrid(us, vs)
        raw_zz = depth_m[vv, uu]
        zz = raw_zz.astype(np.float32) * 0.001 if depth_m.dtype == np.uint16 else raw_zz

        valid = np.isfinite(zz) & (zz >= self.min_range) & (zz <= self.max_range)

        # Masking bounding box target terkunci (margin 22% agar lengan/bahu target tak bocor)
        if target_box is not None and color_shape is not None:
            fh, fw = color_shape[:2]
            sx, sy = dw / float(fw), dh / float(fh)
            x, y, w, h = target_box
            u1 = (x - 0.22 * w) * sx
            u2 = (x + 1.22 * w) * sx
            v1 = (y - 0.08 * h) * sy
            v2 = (y + 1.08 * h) * sy
            in_target = (uu >= u1) & (uu <= u2) & (vv >= v1) & (vv <= v2)
            valid &= ~in_target

        if not np.any(valid):
            return (float('inf'), float('inf'), float('inf'))

        u_v = uu[valid].astype(np.float64)
        v_v = vv[valid].astype(np.float64)
        z_v = zz[valid].astype(np.float64)

        x_cam = (u_v - cx) * z_v / fx
        y_cam = (v_v - cy) * z_v / fy

        # Proyeksi ke base_footprint (R @ p_cam + t)
        R = T_base_cam[:3, :3]
        t = T_base_cam[:3, 3]
        pts_cam = np.vstack((x_cam, y_cam, z_v))  # (3, N)
        pts_base = (R @ pts_cam).T + t            # (N, 3)

        # Saring lantai (< min_z) dan plafon (> max_z), serta bodi depan robot (x > 0.285 m)
        obs_mask = (pts_base[:, 2] >= self.min_z) & (pts_base[:, 2] <= self.max_z) & (pts_base[:, 0] > 0.285)
        if not np.any(obs_mask):
            return (float('inf'), float('inf'), float('inf'))

        obs = pts_base[obs_mask]
        x_clear = obs[:, 0]  # jarak longitudinal dari pusat base_footprint (konsisten dengan 2D LiDAR)
        y_pos = obs[:, 1]

        def _zone_p10(mask):
            vals = x_clear[mask]
            if vals.size < 4:
                return float('inf')
            return float(np.percentile(vals, 10))

        # Koridor robot lebar 0.50 m (+ margin -> |y| <= 0.32 m untuk zona tengah)
        center = _zone_p10(np.abs(y_pos) <= 0.32)
        left = _zone_p10((y_pos > 0.32) & (y_pos <= 0.95))
        right = _zone_p10((y_pos < -0.32) & (y_pos >= -0.95))
        return (left, center, right)
