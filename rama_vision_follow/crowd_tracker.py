"""Multi-Object Crowd Tracker (MOT) Respons Tinggi — Metode Lock & Re-ID Langsung yang Ditingkatkan.

Mempertahankan alur status bersih & prediktif versi sebelumnya:
  UNLOCKED -> ACQUIRING (2 frame, <0.1s) -> LOCKED -> PREDICT (0.9s) -> LOST (2.6s) -> UNLOCKED
dengan peningkatan kecepatan respons:
  1. Akuisisi cepat (2 frame CNN @ >20 FPS) pada kerucut depan lebar (3.0 m x +-0.80 m).
  2. Filter Kalman 2D (odom) berlatensi rendah (Q dipercepat, R diperketat) agar estimasi posisi
     dan kecepatan target langsung merespons perubahan gerak manusia.
  3. Proyeksi titik pandang terakhir (reid_look_xy = pos + 0.35 * vel) saat LOST agar robot cukup
     menoleh tepat ke arah keluarnya target tanpa maju buta atau menyapu bolak-balik.
  4. Pemulihan Re-ID 1-frame instan berbasis 2-Part HSV + Occlusion Freeze (IoU > 0.15).
"""
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_multipart_hist(frame: np.ndarray, box: tuple):
    """Ekstrak histogram HSV 2-bagian: torso atas/baju (20-50%) & torso bawah/celana (52-80%)."""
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


def blend_multipart_hist(old_h, new_h, alpha: float = 0.14):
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
    """Track Kalman 2D (x, y, vx, vy) respons cepat pada frame odom."""

    def __init__(self, track_id: int, cand: dict, now: float):
        self.track_id = track_id
        self.x = np.array([cand['odom'][0], cand['odom'][1], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.08, 0.08, 0.55, 0.55])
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
        dt = max(0.005, min(0.5, now - self.last_predict))
        self.last_predict = now
        # Redam kecepatan lebih cepat saat track sedang miss agar tidak terlempar menyamping saat robot berputar
        damp = 0.78 if self.misses > 0 else (0.96 if dt < 0.06 else 0.90)
        F = np.array([
            [1.0, 0.0, dt,   0.0],
            [0.0, 1.0, 0.0,  dt],
            [0.0, 0.0, damp, 0.0],
            [0.0, 0.0, 0.0,  damp],
        ], dtype=np.float64)
        q_pos = 0.10 * dt
        q_vel = 0.55 * dt
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])
        self.x = F @ self.x
        spd = math.hypot(self.x[2], self.x[3])
        if spd > 1.75:
            self.x[2] *= 1.75 / spd
            self.x[3] *= 1.75 / spd
        self.P = F @ self.P @ F.T + Q

    def update(self, cand: dict, now: float, occluded: bool, update_appearance: bool = True):
        z = np.array([cand['odom'][0], cand['odom'][1]], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([0.022, 0.022])
        y_res = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.P = (np.eye(4) - K @ H) @ self.P

        self.box = cand['box']
        self.rx = cand['rx']
        self.ry = cand['ry']
        self.rz = cand['rz']
        self.conf = cand.get('conf', self.conf)
        self.roi = cand['roi']
        if update_appearance:
            self.hits += 1
        self.misses = 0
        self.last_seen = now
        self.occluded = occluded
        if update_appearance and (not occluded) and cand.get('hist') is not None:
            self.hist = blend_multipart_hist(self.hist, cand['hist'], alpha=0.14)

    @property
    def pos_odom(self) -> tuple:
        return (float(self.x[0]), float(self.x[1]))

    @property
    def vel_odom(self) -> tuple:
        return (float(self.x[2]), float(self.x[3]))


class CrowdTracker:
    """MOT + Mesin Penguncian Target Cepat (UNLOCKED -> ACQUIRING -> LOCKED -> PREDICT -> LOST)."""

    def __init__(
        self,
        lock_acquire_frames: int = 2,
        lock_timeout: float = 2.6,
        predict_timeout: float = 0.9,
        gate_base: float = 0.85,
        gate_max: float = 1.60,
        hist_min_sim: float = 0.44,
        reid_min_sim: float = 0.52,
        engage_max_dist: float = 3.00,
        engage_max_lat: float = 0.80,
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

        self.auto_engage = True
        self.lock_state = 'UNLOCKED'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_look_xy = None
        self.reid_lost_since = None

        self._skip_tid = None
        self._skip_until = 0.0

    def reset_lock(self, now: float = 0.0):
        """Reset kunci ke UNLOCKED (dengan preferensi ganti orang 1.2s bila ada >=2 orang)."""
        if self.locked_track_id is not None:
            self._skip_tid = self.locked_track_id
            self._skip_until = now + 1.2
        self.auto_engage = True
        self.lock_state = 'UNLOCKED'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_look_xy = None
        self.reid_lost_since = None

    def release_to_standby(self):
        """Opsional: tahan di UNLOCKED tanpa auto-engage bila diminta operator."""
        self.auto_engage = False
        self.lock_state = 'UNLOCKED'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_look_xy = None
        self.reid_lost_since = None

    def set_auto_engage(self, enabled: bool):
        self.auto_engage = bool(enabled)
        if not self.auto_engage:
            self.release_to_standby()

    def lock_or_switch_target(self, now: float) -> tuple:
        visible = [
            tr for tr in self.tracks.values()
            if (now - tr.last_seen) <= 0.45 and tr.rx <= 3.80
        ]
        self.auto_engage = True
        if not visible:
            self.lock_state = 'UNLOCKED'
            return False, 'Belum ada target terlihat; mode UNLOCKED siap mengunci otomatis.'

        visible.sort(key=lambda t: abs(t.ry) * 1.8 + 0.35 * t.rx)
        chosen = visible[0]
        if self.lock_state == 'LOCKED' and self.locked_track_id is not None and len(visible) >= 2:
            others = [t for t in visible if t.track_id != self.locked_track_id]
            if others:
                chosen = others[0]

        self.locked_track_id = chosen.track_id
        self.lock_state = 'LOCKED'
        self.reid_gallery_hist = chosen.hist
        self.reid_last_xy = chosen.pos_odom
        self.reid_look_xy = chosen.pos_odom
        self.reid_lost_since = None
        self._skip_tid = None
        return True, f'Target langsung dikunci pada ID #{chosen.track_id} ({chosen.rx:.2f} m).'

    def step_klt_only(self, klt_cand: dict, now: float) -> dict:
        """Pembaruan cepat 30 Hz di sela frame CNN menggunakan Depth-Gated KLT."""
        for tr in self.tracks.values():
            tr.predict(now)

        locked_tr = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
        if self.lock_state == 'LOCKED' and locked_tr is not None and klt_cand is not None:
            locked_tr.update(klt_cand, now, occluded=locked_tr.occluded, update_appearance=False)
            px, py = locked_tr.pos_odom
            vx, vy = locked_tr.vel_odom
            self.reid_last_xy = (px, py)
            self.reid_look_xy = (px + 0.35 * vx, py + 0.35 * vy)
            self.reid_lost_since = None

        return self._build_output(now)

    def step(self, candidates: list, now: float) -> dict:
        for tr in self.tracks.values():
            tr.predict(now)

        track_ids = list(self.tracks.keys())
        matched_t = set()
        matched_c = set()

        if track_ids and candidates:
            cost_mat = np.full((len(track_ids), len(candidates)), 1e6, dtype=np.float64)
            for i, tid in enumerate(track_ids):
                tr = self.tracks[tid]
                dt_miss = max(0.04, now - tr.last_seen)
                gate = min(self.gate_max, self.gate_base + 0.45 * dt_miss)
                for j, c in enumerate(candidates):
                    d_sp = math.hypot(c['odom'][0] - tr.pos_odom[0], c['odom'][1] - tr.pos_odom[1])
                    if d_sp > gate:
                        continue
                    sim = multipart_similarity(tr.hist, c['hist'])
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
                    self.tracks[tid].update(cand, now, occluded=occluded, update_appearance=True)
                    matched_t.add(tid)
                    matched_c.add(c_idx)

        for tid in track_ids:
            if tid not in matched_t:
                self.tracks[tid].misses += 1

        expired = [
            tid for tid, tr in self.tracks.items()
            if (now - tr.last_seen) > (self.lock_timeout if tid == self.locked_track_id else 1.5)
        ]
        for tid in expired:
            if tid == self.locked_track_id:
                self.reid_lost_since = self.reid_lost_since or self.tracks[tid].last_seen
                self.locked_track_id = None
            del self.tracks[tid]

        for j, cand in enumerate(candidates):
            if j not in matched_c:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = PersonTrack(tid, cand, now)

        locked_track = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None

        if self.lock_state == 'UNLOCKED':
            if self.auto_engage:
                eligible = [
                    (tid, tr) for tid, tr in self.tracks.items()
                    if tr.misses == 0 and tr.rx <= self.engage_max_dist and abs(tr.ry) <= self.engage_max_lat
                ]
                # Bila ada >=2 orang sesaat setelah reset_lock, utamakan orang selain target lama
                if len(eligible) >= 2 and now < self._skip_until:
                    filtered = [(tid, tr) for tid, tr in eligible if tid != self._skip_tid]
                    if filtered:
                        eligible = filtered

                best_score = -1.0
                best_tid = None
                for tid, tr in eligible:
                    score = tr.conf / ((1.0 + 2.5 * abs(tr.ry)) * (1.0 + 0.22 * tr.rx))
                    if score > best_score:
                        best_score, best_tid = score, tid

                if best_tid is not None:
                    tr_sel = self.tracks[best_tid]
                    self.locked_track_id = best_tid
                    if tr_sel.hits >= self.lock_acquire_frames:
                        self.lock_state = 'LOCKED'
                        self.reid_gallery_hist = tr_sel.hist
                        self.reid_last_xy = tr_sel.pos_odom
                        self.reid_look_xy = tr_sel.pos_odom
                        self.reid_lost_since = None
                    else:
                        self.lock_state = 'ACQUIRING'

        elif self.lock_state == 'ACQUIRING':
            if locked_track is None or (now - locked_track.last_seen) > 0.8:
                self.lock_state = 'UNLOCKED'
                self.locked_track_id = None
            elif locked_track.hits >= self.lock_acquire_frames:
                self.lock_state = 'LOCKED'
                self.reid_gallery_hist = locked_track.hist
                self.reid_last_xy = locked_track.pos_odom
                self.reid_look_xy = locked_track.pos_odom
                self.reid_lost_since = None

        elif self.lock_state in ('LOCKED', 'PREDICT', 'LOST'):
            if locked_track is not None and locked_track.misses <= 2 and (now - locked_track.last_seen) <= 0.16:
                self.lock_state = 'LOCKED'
                px, py = locked_track.pos_odom
                vx, vy = locked_track.vel_odom
                self.reid_last_xy = (px, py)
                self.reid_look_xy = (px + 0.25 * vx, py + 0.25 * vy)
                self.reid_lost_since = None
                if locked_track.misses == 0 and not locked_track.occluded:
                    self.reid_gallery_hist = blend_multipart_hist(self.reid_gallery_hist, locked_track.hist, alpha=0.12)
            else:
                if self.reid_lost_since is None:
                    self.reid_lost_since = locked_track.last_seen if locked_track is not None else now
                dt_lost = now - self.reid_lost_since

                reid_tid = self._try_reid()
                if reid_tid is not None:
                    self.locked_track_id = reid_tid
                    locked_track = self.tracks[reid_tid]
                    self.lock_state = 'LOCKED'
                    self.reid_last_xy = locked_track.pos_odom
                    self.reid_look_xy = locked_track.pos_odom
                    self.reid_lost_since = None
                elif dt_lost <= self.predict_timeout and locked_track is not None:
                    self.lock_state = 'PREDICT'
                elif dt_lost <= self.lock_timeout:
                    self.lock_state = 'LOST'
                else:
                    self.locked_track_id = None
                    self.reid_gallery_hist = None
                    self.reid_last_xy = None
                    self.reid_look_xy = None
                    self.reid_lost_since = None
                    self.lock_state = 'UNLOCKED'

        return self._build_output(now)

    def _build_output(self, now: float) -> dict:
        locked_tr = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
        out_xy = None
        out_vel = (0.0, 0.0)
        look_only = False

        if self.lock_state in ('LOCKED', 'PREDICT') and locked_tr is not None:
            out_xy = locked_tr.pos_odom
            out_vel = locked_tr.vel_odom
        elif self.lock_state == 'LOST' and self.reid_look_xy is not None:
            out_xy = self.reid_look_xy
            look_only = True

        return {
            'state': self.lock_state,
            'target_id': self.locked_track_id or 0,
            'target_xy': out_xy,
            'target_vel': out_vel,
            'look_only': look_only,
            'locked_track': locked_tr,
            'tracks': list(self.tracks.values()),
            'crowd_count': sum(1 for tr in self.tracks.values() if (now - tr.last_seen) <= 0.35),
        }

    def _try_reid(self):
        if self.reid_gallery_hist is None or self.reid_last_xy is None:
            return None
        best_sim = self.reid_min_sim
        best_tid = None
        for tid, tr in self.tracks.items():
            if tr.misses > 0 or tid == self.locked_track_id:
                continue
            d = math.hypot(tr.pos_odom[0] - self.reid_last_xy[0], tr.pos_odom[1] - self.reid_last_xy[1])
            if d > 2.40:
                continue
            sim = multipart_similarity(self.reid_gallery_hist, tr.hist)
            if sim > best_sim:
                best_sim, best_tid = sim, tid
        return best_tid
