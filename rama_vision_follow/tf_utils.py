"""Utilitas transformasi koordinat homogen 4x4 (NumPy murni, aman untuk ROS 2 Humble & Jazzy)."""
import math
import numpy as np


def tf_to_matrix(tf_stamped) -> np.ndarray:
    """Konversi geometry_msgs/TransformStamped menjadi matriks homogen 4x4."""
    t = tf_stamped.transform.translation
    q = tf_stamped.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)]
    m[1, :3] = [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)]
    m[2, :3] = [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)]
    m[:3, 3] = [t.x, t.y, t.z]
    return m


def apply_transform(m: np.ndarray, p) -> tuple:
    """Terapkan matriks 4x4 ke titik 3D (x, y, z)."""
    v = m @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
    return float(v[0]), float(v[1]), float(v[2])


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
