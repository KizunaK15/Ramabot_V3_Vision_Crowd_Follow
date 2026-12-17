"""Penghindaran Rintangan Reaktif Berbasis 2D LiDAR (RPLIDAR A2M8) untuk Pengikut Kamera D435.

Prinsip Arsitektur Mode 3 RAMABOT V3:
  - Target & perintah gerak utama (pursuit) 100% berasal dari pembacaan kamera D435.
  - 2D LiDAR (/scan) bertugas MURNI sebagai perisai penghindaran rintangan 360 derajat:
    1. Transformasi eksak seluruh sinar LaserScan ke frame base_footprint menggunakan TF URDF.
    2. Masking eliptis dinamis di sekitar posisi target kamera (tx, ty) agar kaki target yang
       sedang diikuti tidak pernah dianggap sebagai halangan, namun orang lain yang melintas
       (crowd crossing) di depan robot tetap dihindari secara otomatis.
    3. Evaluasi 15 koridor sapuan bodi robot (lebar fisik 0.50 m + margin -> koridor 0.62 m)
       dengan pembatasan defleksi sudut (<= 28.6 deg terhadap yaw_target) agar target tidak
       keluar dari FOV kamera D435 (69 deg) selama manuver menghindar.
"""
import math
import numpy as np


def _robust_min(arr: np.ndarray, default: float = 9.99) -> float:
    """Ambil sinar terdekat ke-2 untuk menolak noise 1-sinar tanpa mengabaikan kaki kursi tipis."""
    if arr.size < 2:
        return float(default)
    return float(np.partition(arr, 1)[1])


class LidarObstacleAvoidance:
    def __init__(
        self,
        min_range: float = 0.14,
        max_range: float = 3.20,
        body_half_x: float = 0.305,
        body_half_y: float = 0.265,
        corridor_half_width: float = 0.31,
        obs_stop_dist: float = 0.58,
        obs_slow_dist: float = 1.15,
        side_pinch_dist: float = 0.32,
        mask_radius_long: float = 0.62,
        mask_radius_lat: float = 0.42,
        max_fov_deflection: float = 0.50,
    ):
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self.body_half_x = float(body_half_x)
        self.body_half_y = float(body_half_y)
        self.corridor_half_width = float(corridor_half_width)
        self.obs_stop_dist = float(obs_stop_dist)
        self.obs_slow_dist = float(obs_slow_dist)
        self.side_pinch_dist = float(side_pinch_dist)
        self.mask_radius_long = float(mask_radius_long)
        self.mask_radius_lat = float(mask_radius_lat)
        self.max_fov_deflection = float(max_fov_deflection)
        self._deltas = np.linspace(-self.max_fov_deflection, self.max_fov_deflection, 15, dtype=np.float32)
        self._prev_delta = 0.0

    def extract_points_base(self, scan_msg, T_base_laser: np.ndarray, target_xy=None) -> np.ndarray:
        """Konversi LaserScan ke titik (N, 2) [bx, by] di base_footprint dan masking kaki target."""
        ranges = np.asarray(scan_msg.ranges, dtype=np.float32)
        n = ranges.size
        if n == 0:
            return np.empty((0, 2), dtype=np.float32)

        r_min = max(float(scan_msg.range_min), self.min_range)
        r_max = min(float(scan_msg.range_max), self.max_range)
        valid = np.isfinite(ranges) & (ranges >= r_min) & (ranges <= r_max)
        if not np.any(valid):
            return np.empty((0, 2), dtype=np.float32)

        idx = np.flatnonzero(valid).astype(np.float32)
        r = ranges[valid]
        ang = float(scan_msg.angle_min) + idx * float(scan_msg.angle_increment)
        lx = r * np.cos(ang)
        ly = r * np.sin(ang)

        bx = T_base_laser[0, 0] * lx + T_base_laser[0, 1] * ly + T_base_laser[0, 3]
        by = T_base_laser[1, 0] * lx + T_base_laser[1, 1] * ly + T_base_laser[1, 3]

        outside_body = (np.abs(bx) > self.body_half_x) | (np.abs(by) > self.body_half_y)
        bx = bx[outside_body]
        by = by[outside_body]
        if bx.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        # Masking eliptis terarah di sekitar target manusia dari kamera D435
        if target_xy is not None:
            tx, ty = float(target_xy[0]), float(target_xy[1])
            d_norm = math.hypot(tx, ty)
            if d_norm > 0.25:
                ux, uy = tx / d_norm, ty / d_norm
                dx = bx - tx
                dy = by - ty
                d_along = dx * ux + dy * uy
                d_perp = -dx * uy + dy * ux
                keep = (
                    (d_along / self.mask_radius_long) ** 2
                    + (d_perp / self.mask_radius_lat) ** 2
                ) > 1.0
                bx = bx[keep]
                by = by[keep]

        if bx.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        return np.column_stack((bx, by))

    def sector_clearances(self, pts: np.ndarray) -> dict:
        """Hitung jarak bebas 3 zona depan (L, C, R), pinch samping, dan jarak bebas belakang."""
        if pts.shape[0] < 2:
            return {
                'left': 9.99, 'center': 9.99, 'right': 9.99,
                'pinch_l': 9.99, 'pinch_r': 9.99, 'rear': 9.99,
            }
        bx, by = pts[:, 0], pts[:, 1]
        br = np.hypot(bx, by)
        ba = np.arctan2(by, bx)

        mask_c = (bx > 0.22) & (np.abs(by) <= self.corridor_half_width)
        mask_l = (ba > 0.22) & (ba <= 1.52)
        mask_r = (ba >= -1.52) & (ba < -0.22)
        mask_pl = (bx >= -0.28) & (bx <= 0.40) & (by > self.body_half_y) & (by <= 0.48)
        mask_pr = (bx >= -0.28) & (bx <= 0.40) & (by < -self.body_half_y) & (by >= -0.48)
        mask_rear = (bx < -0.24) & (np.abs(by) <= self.corridor_half_width)

        return {
            'left': _robust_min(br[mask_l]),
            'center': _robust_min(bx[mask_c]),
            'right': _robust_min(br[mask_r]),
            'pinch_l': _robust_min(np.abs(by[mask_pl])),
            'pinch_r': _robust_min(np.abs(by[mask_pr])),
            'rear': _robust_min(np.abs(bx[mask_rear])),
        }

    def modulate_pursuit(
        self,
        pts: np.ndarray,
        tv_cam: float,
        tw_cam: float,
        dist_target: float,
        yaw_target: float,
        kw: float,
        w_max: float,
        depth_clr: tuple = (9.99, 9.99, 9.99),
        fuse_depth: bool = True,
    ):
        """Modulasi kecepatan (v, w) kamera menggunakan koridor bebas 2D LiDAR + proteksi FOV."""
        sec = self.sector_clearances(pts)
        pinch_l, pinch_r = sec['pinch_l'], sec['pinch_r']

        # Proteksi mundur jika suatu saat max_reverse_vel < 0 diaktifkan
        if tv_cam < 0.0 and sec['rear'] <= self.obs_stop_dist:
            tv_cam = 0.0

        # Saat robot diam di standoff (hanya putar mengikuti yaw kamera), jaga agar sudut bodi tak menyenggol dinding
        if tv_cam <= 0.0:
            self._prev_delta = 0.0
            tw_safe = tw_cam
            if tw_safe > 0.0 and pinch_l < self.side_pinch_dist:
                tw_safe = 0.0
            elif tw_safe < 0.0 and pinch_r < self.side_pinch_dist:
                tw_safe = 0.0
            return tv_cam, tw_safe, None, sec

        lookahead = min(max(dist_target - 0.36, 0.52), 1.85)
        if lookahead <= self.obs_stop_dist:
            self._prev_delta *= 0.5
            return tv_cam, tw_cam, None, sec
        bx = pts[:, 0] if pts.shape[0] > 0 else np.empty(0, dtype=np.float32)
        by = pts[:, 1] if pts.shape[0] > 0 else np.empty(0, dtype=np.float32)

        def _corridor_clr(theta: float) -> float:
            if bx.size < 2:
                return lookahead
            ct, st = math.cos(theta), math.sin(theta)
            s_along = bx * ct + by * st
            s_perp = -bx * st + by * ct
            hit = (s_along > 0.22) & (s_along < lookahead) & (np.abs(s_perp) <= self.corridor_half_width)
            return _robust_min(s_along[hit], default=lookahead)

        direct_clr = _corridor_clr(yaw_target)
        if fuse_depth and abs(yaw_target) < 0.30:
            direct_clr = min(direct_clr, float(depth_clr[1]))

        # Jalur lurus menuju target kamera bebas hambatan -> eksekusi 100% gerak murni kamera
        if direct_clr >= min(self.obs_slow_dist, lookahead) and pinch_l >= self.side_pinch_dist and pinch_r >= self.side_pinch_dist:
            self._prev_delta *= 0.5
            return tv_cam, tw_cam, None, sec

        # Evaluasi 15 kandidat celah koridor di sekitar yaw_target (tetap menjaga target dalam FOV D435)
        best_score = -1e9
        best_delta = None
        best_clr = 0.0

        for d in self._deltas:
            delta = float(d)
            theta = yaw_target + delta
            if abs(theta) > 1.05:
                continue
            if delta > 0.03 and pinch_l < self.side_pinch_dist:
                continue
            if delta < -0.03 and pinch_r < self.side_pinch_dist:
                continue

            c_clr = _corridor_clr(theta)
            if fuse_depth and abs(theta) < 0.20:
                c_clr = min(c_clr, float(depth_clr[1]))
            if c_clr <= self.obs_stop_dist:
                continue

            score = (c_clr / max(lookahead, 0.5)) - 0.42 * abs(delta) - 0.18 * abs(delta - self._prev_delta)
            if score > best_score:
                best_score = score
                best_delta = delta
                best_clr = c_clr

        # Seluruh celah dalam FOV kamera tertutup <= obs_stop_dist -> berhenti maju, jaga arah kamera
        if best_delta is None:
            self._prev_delta = 0.0
            nudge = 0.0
            if sec['left'] > sec['right'] + 0.15 and pinch_l >= self.side_pinch_dist:
                nudge = 0.18
            elif sec['right'] > sec['left'] + 0.15 and pinch_r >= self.side_pinch_dist:
                nudge = -0.18
            theta_hold = max(-0.45, min(0.45, yaw_target + nudge))
            tw_hold = max(-w_max, min(w_max, kw * theta_hold))
            return 0.0, tw_hold, 'LIDAR_STOP', sec

        # Ditemukan celah aman -> belok halus mengelilingi rintangan tanpa melepas kunci kamera
        self._prev_delta = 0.65 * best_delta + 0.35 * self._prev_delta
        theta_steer = yaw_target + self._prev_delta
        tw_out = max(-w_max, min(w_max, kw * theta_steer))

        denom = max(self.obs_slow_dist - self.obs_stop_dist, 0.10)
        clr_ratio = max(0.22, min(1.0, (best_clr - self.obs_stop_dist) / denom))
        align_scale = max(0.30, math.cos(min(abs(theta_steer), math.pi / 2.0)))
        tv_out = tv_cam * clr_ratio * align_scale
        return tv_out, tw_out, 'LIDAR_AVOID', sec
