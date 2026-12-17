"""Multi-Object Crowd Tracker berbasis Kalman Filter 2D + Hungarian Assignment + Multi-Part HSV Re-ID.

Dirancang khusus untuk mencegah ID Switch ketika banyak orang berpapasan (crowd crossing)
di depan kamera Intel RealSense D435 pada robot RAMABOT V3:
  1. Melacak SELURUH orang di keramaian secara simultan (ID persisten di frame odom).
  2. Menggunakan ciri penampilan 2-bagian (torso atas + torso bawah/celana) dalam HSV.
  3. Menerapkan Occlusion Freeze (IoU > 0.15 dengan track lain membekukan pembaruan warna).
  4. Menerapkan Re-Identification Gallery ketika target terkunci muncul kembali setelah tertutup.
"""
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_multipart_hist(frame: np.ndarray, box: tuple):
    """Ekstrak histogram HSV 2-bagian: baju (20-50% tinggi) & bawah (52-80% tinggi)."""
    x, y, w, h = box
    fh, fw = frame.shape[:2]

    def _hist_slice(y_lo, y_hi):
        x1 = max(0, int(x + 0.25 * w))
        x2 = min(fw, int(x + 0.75 * w))
        y1 = max(0, int(y + y_lo * h))
        y2 = min(fh, int(y + y_hi * h))
        if (x2 - x1) < 3 or (y2 - y1) < 3:
            return None
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 25, 30), (180, 255, 245))
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        return hist

    return (_hist_slice(0.20, 0.50), _hist_slice(0.52, 0.80))


def multipart_similarity(h_a, h_b) -> float:
    """Kemiripan gabungan [0..1] (bobot 0.65 torso atas + 0.35 torso bawah)."""
    if h_a is None or h_b is None:
        return 0.5
    sims, weights = [], []
    for ha, hb, w in [(h_a[0], h_b[0], 0.65), (h_a[1], h_b[1], 0.35)]:
        if ha is not None and hb is not None:
            bhatt = cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA)
            sims.append(max(0.0, min(1.0, 1.0 - float(bhatt))))
            weights.append(w)
    if not weights:
        return 0.5
    return sum(s * w for s, w in zip(sims, weights)) / sum(weights)


def blend_multipart_hist(old_h, new_h, alpha: float = 0.12):
    if old_h is None:
        return new_h
    if new_h is None:
        return old_h
    out = []
    for oh, nh in zip(old_h, new_h):
        if oh is None:
            out.append(nh)
        elif nh is None:
            out.append(oh)
        else:
            out.append(cv2.addWeighted(oh, 1.0 - alpha, nh, alpha, 0.0))
    return tuple(out)


def box_iou(a: tuple, b: tuple) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / float(max(union, 1))


class PersonTrack:
    """Track Kalman 2D (x, y, vx, vy) pada frame odom untuk satu individu."""

    def __init__(self, track_id: int, cand: dict, now: float):
        self.track_id = track_id
        self.x = np.array([cand['odom'][0], cand['odom'][1], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.15, 0.15, 0.5, 0.5])
        self.box = cand['box']
        self.rx = cand['rx']
        self.ry = cand['ry']
        self.rz = cand['rz']
        self.conf = cand['conf']
        self.roi = cand['roi']
        self.hist = cand['hist']
        self.hits = 1
        self.misses = 0
        self.last_seen = now
        self.last_predict = now
        self.occluded = False

    def predict(self, now: float):
        dt = max(0.01, min(0.5, now - self.last_predict))
        self.last_predict = now
        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 0.92, 0.0],  # velocity damping saat tidak teramati
            [0.0, 0.0, 0.0, 0.92],
        ], dtype=np.float64)
        q_pos = 0.08 * dt
        q_vel = 0.35 * dt
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])
        self.x = F @ self.x
        # Batasi kecepatan manusia wajar (<= 1.6 m/s)
        spd = math.hypot(self.x[2], self.x[3])
        if spd > 1.6:
            self.x[2] *= 1.6 / spd
            self.x[3] *= 1.6 / spd
        self.P = F @ self.P @ F.T + Q

    def update(self, cand: dict, now: float, occluded: bool):
        z = np.array([cand['odom'][0], cand['odom'][1]], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([0.04, 0.04])
        y_res = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.P = (np.eye(4) - K @ H) @ self.P

        self.box = cand['box']
        self.rx = cand['rx']
        self.ry = cand['ry']
        self.rz = cand['rz']
        self.conf = cand['conf']
        self.roi = cand['roi']
        self.hits += 1
        self.misses = 0
        self.last_seen = now
        self.occluded = occluded
        if not occluded:
            self.hist = blend_multipart_hist(self.hist, cand['hist'], alpha=0.12)

    @property
    def pos_odom(self) -> tuple:
        return (float(self.x[0]), float(self.x[1]))

    @property
    def vel_odom(self) -> tuple:
        return (float(self.x[2]), float(self.x[3]))


class CrowdTracker:
    """Pengelola pelacakan keramaian (MOT) dan mesin status penguncian target tunggal."""

    def __init__(
        self,
        lock_acquire_frames: int = 3,
        lock_timeout: float = 4.0,
        predict_timeout: float = 1.5,
        gate_base: float = 0.80,
        gate_max: float = 1.45,
        hist_min_sim: float = 0.45,
        reid_min_sim: float = 0.56,
        engage_max_dist: float = 2.80,
        engage_max_lat: float = 0.70,
        occlusion_iou: float = 0.15,
    ):
        self.lock_acquire_frames = int(lock_acquire_frames)
        self.lock_timeout = float(lock_timeout)
        self.predict_timeout = float(predict_timeout)
        self.gate_base = float(gate_base)
        self.gate_max = float(gate_max)
        self.hist_min_sim = float(hist_min_sim)
        self.reid_min_sim = float(reid_min_sim)
        self.engage_max_dist = float(engage_max_dist)
        self.engage_max_lat = float(engage_max_lat)
        self.occlusion_iou = float(occlusion_iou)

        self.next_id = 1
        self.tracks: dict[int, PersonTrack] = {}

        # Target lock state machine: UNLOCKED | ACQUIRING | LOCKED
        self.lock_state = 'UNLOCKED'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_lost_since = None

    def reset_lock(self):
        self.lock_state = 'UNLOCKED'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_lost_since = None

    def step(self, candidates: list, now: float) -> dict:
        # 1. Prediksi Kalman semua track aktif
        for tr in self.tracks.values():
            tr.predict(now)

        track_ids = list(self.tracks.keys())
        matched_t = set()
        matched_c = set()

        # 2. Asosiasi global optimal (Hungarian Algorithm)
        if track_ids and candidates:
            cost_mat = np.full((len(track_ids), len(candidates)), 1e6, dtype=np.float64)
            for i, tid in enumerate(track_ids):
                tr = self.tracks[tid]
                dt_miss = max(0.05, now - tr.last_seen)
                gate = min(self.gate_max, self.gate_base + 0.35 * dt_miss)
                for j, c in enumerate(candidates):
                    d_sp = math.hypot(c['odom'][0] - tr.pos_odom[0], c['odom'][1] - tr.pos_odom[1])
                    if d_sp > gate:
                        continue
                    sim = multipart_similarity(tr.hist, c['hist'])
                    # Anti-ID-Switch ketat: jangan bypass kemiripan warna saat crossing dekat!
                    if tid == self.locked_track_id and sim < self.hist_min_sim:
                        continue
                    iou_val = box_iou(tr.box, c['box'])
                    cost_mat[i, j] = 0.55 * (d_sp / gate) + 0.35 * (1.0 - sim) + 0.10 * (1.0 - iou_val)

            row_idx, col_idx = linear_sum_assignment(cost_mat)
            for r, c_idx in zip(row_idx, col_idx):
                if cost_mat[r, c_idx] < 1e5:
                    tid = track_ids[r]
                    cand = candidates[c_idx]
                    occluded = any(
                        (k != c_idx) and (box_iou(cand['box'], candidates[k]['box']) > self.occlusion_iou)
                        for k in range(len(candidates))
                    )
                    self.tracks[tid].update(cand, now, occluded=occluded)
                    matched_t.add(tid)
                    matched_c.add(c_idx)

        # 3. Track tak cocok -> tambah misses / hapus jika kadaluwarsa
        for tid in track_ids:
            if tid not in matched_t:
                self.tracks[tid].misses += 1
        expired = [
            tid for tid, tr in self.tracks.items()
            if (now - tr.last_seen) > (self.lock_timeout if tid == self.locked_track_id else 1.8)
        ]
        for tid in expired:
            if tid == self.locked_track_id:
                self.reid_lost_since = self.reid_lost_since or now
                self.locked_track_id = None
            del self.tracks[tid]

        # 4. Kandidat baru -> buat track baru
        for j, cand in enumerate(candidates):
            if j not in matched_c:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = PersonTrack(tid, cand, now)

        # 5. Mesin keadaan target lock & Re-ID pasca-okulasi keramaian
        out_state = self.lock_state
        out_xy = None
        locked_track = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None

        if self.lock_state == 'UNLOCKED':
            best_score = -1.0
            best_tid = None
            for tid, tr in self.tracks.items():
                if tr.misses == 0 and tr.rx <= self.engage_max_dist and abs(tr.ry) <= self.engage_max_lat:
                    score = tr.conf / ((1.0 + 2.8 * abs(tr.ry)) * (1.0 + 0.25 * tr.rx))
                    if score > best_score:
                        best_score, best_tid = score, tid
            if best_tid is not None:
                self.lock_state = 'ACQUIRING'
                self.locked_track_id = best_tid
                out_state = 'ACQUIRING'

        elif self.lock_state == 'ACQUIRING':
            if locked_track is None or (now - locked_track.last_seen) > 0.6:
                self.reset_lock()
                out_state = 'UNLOCKED'
            elif locked_track.hits >= self.lock_acquire_frames:
                self.lock_state = 'LOCKED'
                self.reid_gallery_hist = locked_track.hist
                self.reid_last_xy = locked_track.pos_odom
                self.reid_lost_since = None
                out_state = 'LOCKED'
                out_xy = locked_track.pos_odom

        elif self.lock_state == 'LOCKED':
            if locked_track is not None and locked_track.misses == 0:
                out_xy = locked_track.pos_odom
                self.reid_last_xy = out_xy
                self.reid_lost_since = None
                if not locked_track.occluded:
                    self.reid_gallery_hist = blend_multipart_hist(self.reid_gallery_hist, locked_track.hist, alpha=0.10)
                out_state = 'LOCKED'
            else:
                # Coba Re-ID terhadap track aktif baru jika target muncul lagi dari balik keramaian
                reid_tid = self._try_reid(now)
                if reid_tid is not None:
                    self.locked_track_id = reid_tid
                    locked_track = self.tracks[reid_tid]
                    out_xy = locked_track.pos_odom
                    self.reid_last_xy = out_xy
                    self.reid_lost_since = None
                    out_state = 'LOCKED'
                elif locked_track is not None and (now - locked_track.last_seen) <= self.predict_timeout:
                    out_xy = locked_track.pos_odom
                    out_state = 'PREDICT'
                else:
                    lost_ref = locked_track.last_seen if locked_track is not None else (self.reid_lost_since or now)
                    if (now - lost_ref) > self.lock_timeout:
                        self.reset_lock()
                        out_state = 'UNLOCKED'
                    else:
                        out_state = 'LOST'

        return {
            'state': out_state,
            'target_id': self.locked_track_id or 0,
            'target_xy': out_xy,
            'locked_track': self.tracks.get(self.locked_track_id) if self.locked_track_id else None,
            'tracks': list(self.tracks.values()),
            'crowd_count': sum(1 for tr in self.tracks.values() if tr.misses == 0),
        }

    def _try_reid(self, now: float):
        if self.reid_gallery_hist is None or self.reid_last_xy is None:
            return None
        best_sim = self.reid_min_sim
        best_tid = None
        for tid, tr in self.tracks.items():
            if tr.misses > 0 or tid == self.locked_track_id:
                continue
            d = math.hypot(tr.pos_odom[0] - self.reid_last_xy[0], tr.pos_odom[1] - self.reid_last_xy[1])
            if d > self.gate_max * 1.25:
                continue
            sim = multipart_similarity(self.reid_gallery_hist, tr.hist)
            if sim > best_sim:
                best_sim, best_tid = sim, tid
        return best_tid
