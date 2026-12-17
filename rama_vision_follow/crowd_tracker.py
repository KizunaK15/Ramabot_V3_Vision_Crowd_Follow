"""Multi-Object Crowd Tracker (MOT) dengan Pelepasan Kunci & Pergantian Target Otomatis.

Empat Kriteria Otomatis Pelepasan Kunci & Pergantian Target (Autonomous Lock-Release & Handover):
  1. ACTIVE_HANDOVER : Target lama diam stasioner (< 0.28 m di odom) >= 4.0 detik DAN muncul kandidat
                       lain yang aktif bergerak / lebih dekat di zona depan -> langsung pindah target.
  2. IDLE_TIMEOUT    : Target duduk/berdiri diam stasioner >= 8.0 detik -> lepas kunci otomatis ke
                       UNLOCKED dan tandai titik duduk sebagai Parked Zone (radius 0.45 m) agar robot
                       tidak mengunci ulang orang yang sedang duduk sampai ia berdiri & berjalan.
  3. PATH_BLOCKED    : Jalur menuju target terhalang penuh (LIDAR_STOP / OBS_STOP) >= 5.0 detik ->
                       lepas kunci otomatis & parkir titik tersebut agar bebas pindah ke target lain.
  4. FOV_EXIT        : Target keluar jangkauan / hilang visual > 1.8 detik (atau > 1.1 detik bila
                       menepi dari jarak dekat < 0.90 m) -> lepas kunci otomatis & siap ganti target.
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
    """Track Kalman 2D (x, y, vx, vy) pada frame odom lengkap dengan detektor stasioner."""

    def __init__(self, track_id: int, cand: dict, now: float, idle_radius: float = 0.28):
        self.track_id = track_id
        self.idle_radius = float(idle_radius)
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

        # Jangkar posisi dunia (odom) untuk mengukur berapa lama orang ini duduk/berdiri diam
        self.anchor_odom = (float(cand['odom'][0]), float(cand['odom'][1]))
        self.anchor_since = now

    def predict(self, now: float):
        dt = max(0.005, min(0.5, now - self.last_predict))
        self.last_predict = now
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

        # Reset timer diam apabila target benar-benar berpindah melampaui radius stasioner (adaptif thd noise depth jarak jauh)
        eff_idle_rad = self.idle_radius + 0.06 * max(0.0, self.rx - 1.20)
        if math.hypot(self.x[0] - self.anchor_odom[0], self.x[1] - self.anchor_odom[1]) > eff_idle_rad:
            self.anchor_odom = (float(self.x[0]), float(self.x[1]))
            self.anchor_since = now

    def idle_duration(self, now: float) -> float:
        return max(0.0, now - self.anchor_since)

    @property
    def pos_odom(self) -> tuple:
        return (float(self.x[0]), float(self.x[1]))

    @property
    def vel_odom(self) -> tuple:
        return (float(self.x[2]), float(self.x[3]))

    @property
    def speed(self) -> float:
        return math.hypot(float(self.x[2]), float(self.x[3]))


class CrowdTracker:
    """MOT + Mesin Penguncian, Pelepasan Otomatis, & Pergantian Target (Auto-Release & Handover)."""

    def __init__(
        self,
        lock_acquire_frames: int = 2,
        lock_timeout: float = 1.8,
        close_exit_timeout: float = 1.0,
        predict_timeout: float = 0.8,
        idle_release_timeout: float = 8.0,
        handover_idle_timeout: float = 4.0,
        blocked_release_timeout: float = 5.0,
        idle_move_radius: float = 0.28,
        parked_zone_radius: float = 0.45,
        max_lock_distance: float = 3.70,
        gate_base: float = 0.85,
        gate_max: float = 1.60,
        hist_min_sim: float = 0.44,
        reid_min_sim: float = 0.56,
        engage_max_dist: float = 2.85,
        engage_max_lat: float = 0.75,
        occlusion_iou: float = 0.15,
    ):
        self.lock_acquire_frames = int(lock_acquire_frames)
        self.lock_timeout = float(lock_timeout)
        self.close_exit_timeout = float(close_exit_timeout)
        self.predict_timeout = float(predict_timeout)
        self.idle_release_timeout = float(idle_release_timeout)
        self.handover_idle_timeout = float(handover_idle_timeout)
        self.blocked_release_timeout = float(blocked_release_timeout)
        self.idle_move_radius = float(idle_move_radius)
        self.parked_zone_radius = float(parked_zone_radius)
        self.max_lock_distance = float(max_lock_distance)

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
        self.last_locked_rx = 1.5
        self.blocked_since = None
        self.last_event = 'INIT'

        self._skip_tid = None
        self._skip_until = 0.0
        # Daftar titik duduk/diam yang sudah dilepas agar tidak langsung terkunci ulang sebelum orangnya berjalan
        self._parked_zones: list[dict] = []

    def _park_position(self, xy: tuple, tid: int, now: float, ttl: float = 60.0):
        if xy is None:
            return
        self._parked_zones = [
            z for z in self._parked_zones
            if now < z['until'] and math.hypot(z['xy'][0] - xy[0], z['xy'][1] - xy[1]) > 0.25
        ]
        self._parked_zones.append({'xy': (float(xy[0]), float(xy[1])), 'tid': tid, 'until': now + ttl})

    def _refresh_parked_zones(self, now: float):
        """Hapus zona parkir secara otomatis begitu orang di titik tersebut berdiri & berjalan keluar radius."""
        if not self._parked_zones:
            return
        kept = []
        for pz in self._parked_zones:
            if now >= pz['until']:
                continue
            tr = self.tracks.get(pz['tid'])
            if tr is not None:
                dist_from_park = math.hypot(tr.pos_odom[0] - pz['xy'][0], tr.pos_odom[1] - pz['xy'][1])
                if dist_from_park > self.parked_zone_radius:
                    # Orang tersebut sudah beranjak jalan -> hapus status parkirnya!
                    continue
            kept.append(pz)
        self._parked_zones = kept

    def is_track_parked(self, tr: PersonTrack, now: float) -> bool:
        for pz in self._parked_zones:
            if now < pz['until']:
                if math.hypot(tr.pos_odom[0] - pz['xy'][0], tr.pos_odom[1] - pz['xy'][1]) <= self.parked_zone_radius:
                    if tr.speed < 0.28:
                        return True
        return False

    def _clear_lock_fields(self):
        self.locked_track_id = None
        self.reid_gallery_hist = None
        self.reid_last_xy = None
        self.reid_look_xy = None
        self.reid_lost_since = None
        self.blocked_since = None

    def _engage_track(self, tr: PersonTrack, reason: str):
        self.locked_track_id = tr.track_id
        self.lock_state = 'LOCKED'
        self.reid_gallery_hist = tr.hist
        self.reid_last_xy = tr.pos_odom
        self.reid_look_xy = tr.pos_odom
        self.last_locked_rx = tr.rx
        self.reid_lost_since = None
        self.blocked_since = None
        tr.anchor_odom = tr.pos_odom
        tr.anchor_since = tr.last_seen
        self.last_event = reason

    def reset_lock(self, now: float = 0.0):
        """Lepas target saat ini & parkir titik diamnya agar otomatis berpindah ke target lain."""
        if self.locked_track_id is not None:
            self._skip_tid = self.locked_track_id
            self._skip_until = now + 2.5
            tr = self.tracks.get(self.locked_track_id)
            if tr is not None:
                self._park_position(tr.pos_odom, tr.track_id, now, ttl=25.0)
        self.auto_engage = True
        self.lock_state = 'UNLOCKED'
        self._clear_lock_fields()
        self.last_event = 'MANUAL_RESET'

    def release_to_standby(self):
        self.auto_engage = False
        self.lock_state = 'UNLOCKED'
        self._clear_lock_fields()
        self.last_event = 'MANUAL_RELEASE'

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
                old_tr = self.tracks.get(self.locked_track_id)
                if old_tr is not None:
                    self._park_position(old_tr.pos_odom, old_tr.track_id, now, ttl=20.0)
                chosen = others[0]

        # Hapus zona parkir pada target yang sengaja dipilih manual
        self._parked_zones = [
            pz for pz in self._parked_zones
            if math.hypot(pz['xy'][0] - chosen.pos_odom[0], pz['xy'][1] - chosen.pos_odom[1]) > self.parked_zone_radius
        ]
        self._engage_track(chosen, f'MANUAL_LOCK->#{chosen.track_id}')
        return True, f'Target dikunci pada ID #{chosen.track_id} ({chosen.rx:.2f} m).'

    def step_klt_only(self, klt_cand: dict, now: float, is_path_blocked: bool = False) -> dict:
        for tr in self.tracks.values():
            tr.predict(now)

        locked_tr = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
        if self.lock_state == 'LOCKED' and locked_tr is not None and klt_cand is not None:
            locked_tr.update(klt_cand, now, occluded=locked_tr.occluded, update_appearance=False)
            px, py = locked_tr.pos_odom
            vx, vy = locked_tr.vel_odom
            self.reid_last_xy = (px, py)
            self.reid_look_xy = (px + 0.25 * vx, py + 0.25 * vy)
            self.last_locked_rx = locked_tr.rx
            self.reid_lost_since = None

        self._check_autonomous_release_and_handover(now, is_path_blocked)
        return self._build_output(now)

    def _find_handover_candidate(self, locked_tr: PersonTrack, now: float):
        """Cari orang lain di zona depan yang aktif bergerak atau jelas lebih dekat dari target diam."""
        best_score = -1.0
        best_tr = None
        for tid, tr in self.tracks.items():
            if tid == locked_tr.track_id or tr.misses > 0:
                continue
            if self.is_track_parked(tr, now):
                continue
            if tr.rx > self.engage_max_dist or abs(tr.ry) > self.engage_max_lat:
                continue
            is_moving = (tr.speed >= 0.18) or (tr.idle_duration(now) < 2.0 and tr.hits >= 2)
            is_closer = tr.rx < (locked_tr.rx - 0.22)
            if not (is_moving or is_closer):
                continue
            score = (1.35 if is_moving else 1.0) * tr.conf / ((1.0 + 2.2 * abs(tr.ry)) * (1.0 + 0.25 * tr.rx))
            if score > best_score:
                best_score = score
                best_tr = tr
        return best_tr

    def _check_autonomous_release_and_handover(self, now: float, is_path_blocked: bool):
        """Evaluasi kriteria pelepasan otomatis & pergantian target saat LOCKED."""
        if self.lock_state != 'LOCKED' or self.locked_track_id is None:
            self.blocked_since = None
            return
        ltr = self.tracks.get(self.locked_track_id)
        if ltr is None:
            return

        # 1. Target menjauh melampaui batas maksimum penguncian
        if ltr.misses == 0 and ltr.rx > self.max_lock_distance:
            self._skip_tid = ltr.track_id
            self._skip_until = now + 2.0
            self.lock_state = 'UNLOCKED'
            self._clear_lock_fields()
            self.last_event = 'AUTO_RELEASE:MAX_RANGE'
            return

        idle_dt = ltr.idle_duration(now)

        # 2. Active Mover Handover: target lama diam >= 4.0s & ada target baru yang aktif di depan
        if self.handover_idle_timeout > 0.0 and idle_dt >= self.handover_idle_timeout:
            cand_tr = self._find_handover_candidate(ltr, now)
            if cand_tr is not None:
                self._park_position(ltr.pos_odom, ltr.track_id, now, ttl=60.0)
                self._engage_track(cand_tr, f'AUTO_SWITCH:#{ltr.track_id}->#{cand_tr.track_id}')
                return

        # 3. Solo Idle / Seated Timeout: target duduk/berdiri diam >= 8.0s tanpa berpindah
        if self.idle_release_timeout > 0.0 and idle_dt >= self.idle_release_timeout:
            self._park_position(ltr.pos_odom, ltr.track_id, now, ttl=60.0)
            self._skip_tid = ltr.track_id
            self._skip_until = now + 3.0
            self.lock_state = 'UNLOCKED'
            self._clear_lock_fields()
            self.last_event = 'AUTO_RELEASE:IDLE_TIMEOUT'
            return

        # 4. Blocked Path Timeout: robot tertahan LIDAR_STOP/OBS_STOP >= 5.0s
        if is_path_blocked and idle_dt >= 1.2:
            if self.blocked_since is None:
                self.blocked_since = now
            elif self.blocked_release_timeout > 0.0 and (now - self.blocked_since) >= self.blocked_release_timeout:
                self._park_position(ltr.pos_odom, ltr.track_id, now, ttl=45.0)
                self._skip_tid = ltr.track_id
                self._skip_until = now + 3.0
                self.lock_state = 'UNLOCKED'
                self._clear_lock_fields()
                self.last_event = 'AUTO_RELEASE:PATH_BLOCKED'
                return
        else:
            self.blocked_since = None

    def step(self, candidates: list, now: float, is_path_blocked: bool = False) -> dict:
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
            if (now - tr.last_seen) > (max(self.lock_timeout, 2.2) if tid == self.locked_track_id else 1.5)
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
                self.tracks[tid] = PersonTrack(tid, cand, now, idle_radius=self.idle_move_radius)

        self._refresh_parked_zones(now)

        # Evaluasi kriteria auto-release & handover terlebih dahulu bila sedang LOCKED
        if self.lock_state in ('LOCKED', 'PREDICT', 'LOST'):
            locked_track = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
            if locked_track is not None and locked_track.misses <= 2 and (now - locked_track.last_seen) <= 0.16:
                self.lock_state = 'LOCKED'
                px, py = locked_track.pos_odom
                vx, vy = locked_track.vel_odom
                self.reid_last_xy = (px, py)
                self.reid_look_xy = (px + 0.25 * vx, py + 0.25 * vy)
                self.last_locked_rx = locked_track.rx
                self.reid_lost_since = None
                if locked_track.misses == 0 and not locked_track.occluded:
                    self.reid_gallery_hist = blend_multipart_hist(self.reid_gallery_hist, locked_track.hist, alpha=0.12)
                self._check_autonomous_release_and_handover(now, is_path_blocked)
            else:
                self.blocked_since = None
                if self.reid_lost_since is None:
                    self.reid_lost_since = locked_track.last_seen if locked_track is not None else now
                dt_lost = now - self.reid_lost_since
                eff_timeout = self.close_exit_timeout if self.last_locked_rx < 0.90 else self.lock_timeout

                reid_tid = self._try_reid(now)
                if reid_tid is not None:
                    self.locked_track_id = reid_tid
                    locked_track = self.tracks[reid_tid]
                    self.lock_state = 'LOCKED'
                    self.reid_last_xy = locked_track.pos_odom
                    self.reid_look_xy = locked_track.pos_odom
                    self.last_locked_rx = locked_track.rx
                    self.reid_lost_since = None
                    self.last_event = f'REID_RECOVERED:#{reid_tid}'
                elif dt_lost <= self.predict_timeout and locked_track is not None:
                    self.lock_state = 'PREDICT'
                elif dt_lost <= eff_timeout:
                    self.lock_state = 'LOST'
                else:
                    self._skip_tid = self.locked_track_id
                    self._skip_until = now + 2.0
                    self.lock_state = 'UNLOCKED'
                    self._clear_lock_fields()
                    self.last_event = 'AUTO_RELEASE:FOV_EXIT'

        # Bila UNLOCKED (termasuk tepat pada frame yang sama setelah auto-release!), langsung cek target baru!
        if self.lock_state == 'UNLOCKED':
            if self.auto_engage:
                eligible = [
                    (tid, tr) for tid, tr in self.tracks.items()
                    if tr.misses == 0
                    and not self.is_track_parked(tr, now)
                    and tr.rx <= self.engage_max_dist
                    and abs(tr.ry) <= self.engage_max_lat
                ]
                if len(eligible) >= 2 and now < self._skip_until:
                    filtered = [(tid, tr) for tid, tr in eligible if tid != self._skip_tid]
                    if filtered:
                        eligible = filtered

                best_score = -1.0
                best_tid = None
                for tid, tr in eligible:
                    # Utamakan kandidat yang aktif bergerak dibanding orang yang duduk diam di latar belakang
                    active_bonus = 1.35 if (tr.speed >= 0.15 or tr.idle_duration(now) < 3.0) else 0.85
                    score = active_bonus * tr.conf / ((1.0 + 2.5 * abs(tr.ry)) * (1.0 + 0.22 * tr.rx))
                    if score > best_score:
                        best_score, best_tid = score, tid

                if best_tid is not None:
                    tr_sel = self.tracks[best_tid]
                    self.locked_track_id = best_tid
                    if tr_sel.hits >= self.lock_acquire_frames:
                        self._engage_track(tr_sel, f'AUTO_LOCK->#{best_tid}')
                    else:
                        self.lock_state = 'ACQUIRING'

        elif self.lock_state == 'ACQUIRING':
            locked_track = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
            if locked_track is None or (now - locked_track.last_seen) > 0.8 or self.is_track_parked(locked_track, now):
                self.lock_state = 'UNLOCKED'
                self.locked_track_id = None
            elif locked_track.hits >= self.lock_acquire_frames:
                self._engage_track(locked_track, f'AUTO_LOCK->#{locked_track.track_id}')

        return self._build_output(now)

    def _build_output(self, now: float) -> dict:
        locked_tr = self.tracks.get(self.locked_track_id) if self.locked_track_id is not None else None
        out_xy = None
        out_vel = (0.0, 0.0)
        look_only = False
        idle_s = 0.0
        blocked_s = (now - self.blocked_since) if (self.blocked_since is not None) else 0.0

        if self.lock_state in ('LOCKED', 'PREDICT') and locked_tr is not None:
            out_xy = locked_tr.pos_odom
            out_vel = locked_tr.vel_odom
            idle_s = locked_tr.idle_duration(now)
        elif self.lock_state == 'LOST' and self.reid_look_xy is not None:
            out_xy = self.reid_look_xy
            look_only = True

        parked_ids = {
            tr.track_id for tr in self.tracks.values() if self.is_track_parked(tr, now)
        }
        return {
            'state': self.lock_state,
            'target_id': self.locked_track_id or 0,
            'target_xy': out_xy,
            'target_vel': out_vel,
            'look_only': look_only,
            'idle_s': idle_s,
            'blocked_s': blocked_s,
            'last_event': self.last_event,
            'parked_ids': parked_ids,
            'locked_track': locked_tr,
            'tracks': list(self.tracks.values()),
            'crowd_count': sum(1 for tr in self.tracks.values() if (now - tr.last_seen) <= 0.35),
        }

    def _try_reid(self, now: float):
        if self.reid_gallery_hist is None or self.reid_last_xy is None:
            return None
        best_sim = self.reid_min_sim
        best_tid = None
        for tid, tr in self.tracks.items():
            if tr.misses > 0 or tid == self.locked_track_id or self.is_track_parked(tr, now):
                continue
            d = math.hypot(tr.pos_odom[0] - self.reid_last_xy[0], tr.pos_odom[1] - self.reid_last_xy[1])
            if d > 1.85:
                continue
            sim = multipart_similarity(self.reid_gallery_hist, tr.hist)
            if sim > best_sim:
                best_sim, best_tid = sim, tid
        return best_tid
