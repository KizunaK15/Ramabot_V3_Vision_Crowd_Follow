"""Multi-Object Crowd Tracker + 6-State Hierarchical Target Lifecycle FSM.

Mesin Status Siklus Hidup Target (6-State FSM untuk Penelitian HRI & Pengikutan Manusia):
  1. STANDBY   : Target dilepaskan secara eksplisit (disengaged); robot diam & TIDAK mengunci otomatis.
  2. UNLOCKED  : Siaga aktif memindai kerucut interaksi depan (dilengkapi anti-relock cooldown).
  3. ACQUIRING : Verifikasi persistensi temporal sebelum menggerakkan aktuator.
  4. LOCKED    : Penguncian multi-isyarat (Kalman 2D odom + Hungarian + 2-Part HSV + Depth-Gated KLT).
  5. PREDICT   : Coasting kecepatan konstan Kalman selama okulasi singkat (<= predict_timeout).
  6. SEARCHING : Pencarian aktif berbasis Last-Known-Position (LKP) & sapuan arah keluar (exit_dir)
                 dengan pencocokan Wide-FOV Multi-Part HSV Re-ID Gallery hingga search_timeout.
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
        self.P = np.diag([0.12, 0.12, 0.45, 0.45])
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
        damp = 0.96 if dt < 0.06 else 0.90
        F = np.array([
            [1.0, 0.0, dt,   0.0],
            [0.0, 1.0, 0.0,  dt],
            [0.0, 0.0, damp, 0.0],
            [0.0, 0.0, 0.0,  damp],
        ], dtype=np.float64)
        q_pos = 0.06 * dt
        q_vel = 0.30 * dt
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])
        self.x = F @ self.x
        spd = math.hypot(self.x[2], self.x[3])
        if spd > 1.65:
            self.x[2] *= 1.65 / spd
            self.x[3] *= 1.65 / spd
        self.P = F @ self.P @ F.T + Q

    def update(self, cand: dict, now: float, occluded: bool, update_appearance: bool = True):
        z = np.array([cand['odom'][0], cand['odom'][1]], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([0.035, 0.035])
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
            self.hist = blend_multipart_hist(self.hist, cand['hist'], alpha=0.12)

    @property
    def pos_odom(self) -> tuple:
        return (float(self.x[0]), float(self.x[1]))

    @property
    def vel_odom(self) -> tuple:
        return (float(self.x[2]), float(self.x[3]))


class CrowdTracker:
    """Pengelola MOT keramaian dan 6-State FSM (STANDBY/UNLOCKED/ACQUIRING/LOCKED/PREDICT/SEARCHING)."""

    def __init__(
        self,
        lock_acquire_frames: int = 4,
        predict_timeout: float = 1.1,
        search_timeout: float = 7.5,
        gate_base: float = 0.80,
        gate_max: float = 1.50,
        hist_min_sim: float = 0.45,
        reid_min_sim: float = 0.54,
        engage_max_dist: float = 2.60,
        engage_max_lat: float = 0.55,
        occlusion_iou: float = 0.15,
        release_cooldown: float = 3.5,
        auto_engage: bool = True,
    ):
        self.lock_acquire_frames = int(lock_acquire_frames)
        self.predict_timeout = float(predict_timeout)
        self.search_timeout = float(search_timeout)
        self.gate_base = float(gate_base)
        self.gate_max = float(gate_max)
        self.hist_min_sim = float(hist_min_sim)
        self.reid_min_sim = float(reid_min_sim)
        self.engage_max_dist = float(engage_max_dist)
        self.engage_max_lat = float(engage_max_lat)
        self.occlusion_iou = float(occlusion_iou)
        self.release_cooldown = float(release_cooldown)
        self.auto_engage = bool(auto_engage)

        self.next_id = 1
        self.tracks: dict[int, PersonTrack] = {}

        self.lock_state = 'UNLOCKED' if self.auto_engage else 'STANDBY'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_lost_since = None
        self.exit_dir = 1  # +1 = keluar ke sisi kiri (+y_base), -1 = keluar ke sisi kanan (-y_base)

        # Anti-relock cooldown saat operator melakukan reset_lock di depan target lama
        self._suppressed_tid = None
        self._suppressed_xy = None
        self._suppress_until = 0.0

    def release_to_standby(self):
        """Lepaskan target sepenuhnya ke mode STANDBY (tidak akan auto-lock sebelum diaktifkan lagi)."""
        self.auto_engage = False
        self.lock_state = 'STANDBY'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_lost_since = None

    def set_auto_engage(self, enabled: bool, now: float = 0.0):
        self.auto_engage = bool(enabled)
        if not self.auto_engage:
            self.release_to_standby()
        elif self.lock_state == 'STANDBY':
            self.lock_state = 'UNLOCKED'

    def reset_lock(self, now: float = 0.0):
        """Lepas target saat ini dengan cooldown 3.5 detik agar tidak langsung mengunci orang yang sama."""
        if self.locked_track_id is not None:
            self._suppressed_tid = self.locked_track_id
            tr = self.tracks.get(self.locked_track_id)
            self._suppressed_xy = tr.pos_odom if tr is not None else self.reid_last_xy
            self._suppress_until = now + self.release_cooldown
        self.auto_engage = True
        self.lock_state = 'UNLOCKED'
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_lost_since = None

    def lock_or_switch_target(self, now: float) -> tuple:
        """Kunci target paling tengah sekarang juga, atau pindah ke orang berikutnya di keramaian."""
        visible = [
            tr for tr in self.tracks.values()
            if (now - tr.last_seen) <= 0.45 and tr.rx <= 3.60
        ]
        if not visible:
            self.auto_engage = True
            self.lock_state = 'UNLOCKED'
            return False, 'Belum ada manusia terlihat; mode ARMED (UNLOCKED) diaktifkan.'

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
        self.reid_lost_since = None
        self._suppressed_tid = None
        self.exit_dir = 1 if chosen.ry >= 0.0 else -1
        return True, f'Target dikunci pada ID #{chosen.track_id} (jarak {chosen.rx:.2f} m).'

    def _is_suppressed(self, tid: int, tr: PersonTrack, now: float) -> bool:
        if now >= self._suppress_until:
            return False
        if tid == self._suppressed_tid:
            return True
        if self._suppressed_xy is not None:
            if math.hypot(tr.pos_odom[0] - self._suppressed_xy[0], tr.pos_odom[1] - self._suppressed_xy[1]) < 0.70:
                return True
        return False

    def step_klt_only(self, klt_cand: dict, now: float) -> dict:
        """Pembaruan cepat 30 Hz di sela frame CNN menggunakan Depth-Gated KLT pada target terkunci."""
        for tr in self.tracks.values():
            tr.predict(now)

        locked_tr = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
        if self.lock_state == 'LOCKED' and locked_tr is not None and klt_cand is not None:
            locked_tr.update(klt_cand, now, occluded=locked_tr.occluded, update_appearance=False)
            self.reid_last_xy = locked_tr.pos_odom
            self.reid_lost_since = None
            if abs(locked_tr.ry) > 0.10:
                self.exit_dir = 1 if locked_tr.ry >= 0.0 else -1

        return self._build_output(now)

    def step(self, candidates: list, now: float) -> dict:
        """Pembaruan penuh MOT saat hasil deteksi asinkron YOLOv8n selesai."""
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
                gate = min(self.gate_max, self.gate_base + 0.40 * dt_miss)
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
            if (now - tr.last_seen) > (self.search_timeout if tid == self.locked_track_id else 1.8)
        ]
        for tid in expired:
            if tid == self.locked_track_id:
                self.reid_lost_since = self.reid_lost_since or now
                self.locked_track_id = None
            del self.tracks[tid]

        for j, cand in enumerate(candidates):
            if j not in matched_c:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = PersonTrack(tid, cand, now)

        # Evaluasi transisi 6-State FSM
        locked_track = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None

        if self.lock_state == 'STANDBY':
            pass

        elif self.lock_state == 'UNLOCKED':
            if self.auto_engage:
                best_score = -1.0
                best_tid = None
                for tid, tr in self.tracks.items():
                    if self._is_suppressed(tid, tr, now):
                        continue
                    if tr.misses == 0 and tr.rx <= self.engage_max_dist and abs(tr.ry) <= self.engage_max_lat:
                        score = tr.conf / ((1.0 + 2.8 * abs(tr.ry)) * (1.0 + 0.25 * tr.rx))
                        if score > best_score:
                            best_score, best_tid = score, tid
                if best_tid is not None:
                    self.lock_state = 'ACQUIRING'
                    self.locked_track_id = best_tid

        elif self.lock_state == 'ACQUIRING':
            if locked_track is None or (now - locked_track.last_seen) > 1.1:
                self.lock_state = 'UNLOCKED' if self.auto_engage else 'STANDBY'
                self.locked_track_id = None
            elif locked_track.hits >= self.lock_acquire_frames:
                self.lock_state = 'LOCKED'
                self.reid_gallery_hist = locked_track.hist
                self.reid_last_xy = locked_track.pos_odom
                self.reid_lost_since = None
                self.exit_dir = 1 if locked_track.ry >= 0.0 else -1

        elif self.lock_state in ('LOCKED', 'PREDICT', 'SEARCHING'):
            if locked_track is not None and locked_track.misses == 0:
                self.lock_state = 'LOCKED'
                self.reid_last_xy = locked_track.pos_odom
                self.reid_lost_since = None
                if abs(locked_track.ry) > 0.10:
                    self.exit_dir = 1 if locked_track.ry >= 0.0 else -1
                if not locked_track.occluded:
                    self.reid_gallery_hist = blend_multipart_hist(self.reid_gallery_hist, locked_track.hist, alpha=0.10)
            else:
                if self.reid_lost_since is None:
                    self.reid_lost_since = locked_track.last_seen if locked_track is not None else now
                dt_lost = now - self.reid_lost_since

                # Coba Re-ID (gerbang spasial diperlebar selama mode SEARCHING aktif)
                reid_tid = self._try_reid(wide_search=(dt_lost > self.predict_timeout))
                if reid_tid is not None:
                    self.locked_track_id = reid_tid
                    locked_track = self.tracks[reid_tid]
                    self.lock_state = 'LOCKED'
                    self.reid_last_xy = locked_track.pos_odom
                    self.reid_lost_since = None
                elif dt_lost <= self.predict_timeout and locked_track is not None:
                    self.lock_state = 'PREDICT'
                elif dt_lost <= self.search_timeout:
                    self.lock_state = 'SEARCHING'
                else:
                    # Target tidak ditemukan setelah pencarian aktif selesai -> auto-release bersih
                    self.locked_track_id = None
                    self.reid_gallery_hist = None
                    self.reid_last_xy = None
                    self.reid_lost_since = None
                    self.lock_state = 'UNLOCKED' if self.auto_engage else 'STANDBY'

        return self._build_output(now)

    def _build_output(self, now: float) -> dict:
        locked_tr = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
        out_xy = None
        out_vel = (0.0, 0.0)
        is_lkp = False

        if self.lock_state in ('LOCKED', 'PREDICT') and locked_tr is not None:
            out_xy = locked_tr.pos_odom
            out_vel = locked_tr.vel_odom
        elif self.lock_state == 'SEARCHING' and self.reid_last_xy is not None:
            out_xy = self.reid_last_xy
            is_lkp = True

        search_elapsed = (now - self.reid_lost_since) if (self.reid_lost_since is not None) else 0.0
        return {
            'state': self.lock_state,
            'target_id': self.locked_track_id or 0,
            'target_xy': out_xy,
            'target_vel': out_vel,
            'is_lkp': is_lkp,
            'exit_dir': self.exit_dir,
            'search_elapsed': search_elapsed,
            'locked_track': locked_tr,
            'tracks': list(self.tracks.values()),
            'crowd_count': sum(1 for tr in self.tracks.values() if (now - tr.last_seen) <= 0.35),
        }

    def _try_reid(self, wide_search: bool = False):
        if self.reid_gallery_hist is None or self.reid_last_xy is None:
            return None
        best_sim = self.reid_min_sim
        best_tid = None
        max_dist = 2.90 if wide_search else (self.gate_max * 1.25)
        for tid, tr in self.tracks.items():
            if tr.misses > 0 or tid == self.locked_track_id:
                continue
            d = math.hypot(tr.pos_odom[0] - self.reid_last_xy[0], tr.pos_odom[1] - self.reid_last_xy[1])
            if d > max_dist:
                continue
            sim = multipart_similarity(self.reid_gallery_hist, tr.hist)
            if sim > best_sim:
                best_sim, best_tid = sim, tid
        return best_tid
