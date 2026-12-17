# RAMABOT V3 — Mode 3: Dual-Rate 30 Hz RGB-D Crowd Tracking, Active Re-ID Search & 2D LiDAR Avoidance

Repositori penelitian & implementasi **Mode 3 RAMABOT V3** (`rama_vision_follow`, ROS 2 Humble `ament_python`) pada **NVIDIA Jetson Xavier NX (`MODE_15W_6CORE`)**: pengikutan manusia (*person-following*) berbasis kamera **Intel RealSense D435 (`424×240 @ 30 Hz`)** dengan arsitektur **Decoupled Dual-Rate Perception (`> 20–30 FPS`)**, **6-State Target Lifecycle FSM (Acquire, Lock, Active LKP/Directional Search, Standby Release)**, dan **RPLIDAR A2M8 2D LiDAR Swept-Corridor Obstacle Avoidance**.

## Kontribusi Metodologis & Arsitektur Penelitian

1. **Decoupled Dual-Rate Perception (`25–30 FPS` pada 15W Edge CPU):**
   - **Aspect-Ratio-Aligned Rectangular CNN (`yolov8n_192x320.onnx`, `1,3 GFLOPs`):** Menghilangkan 43,4% komputasi *letterbox padding* kosong pada aliran citra 16:9 (`424×240`), memangkas GFLOPs sebesar **65%** dibanding `416×416` tanpa menurunkan resolusi horizontal objek.
   - **30 Hz 3D Depth-Gated Pyramidal KLT Optical Flow (`rgbd_klt_tracker.py`):** Melacak target pada setiap frame kamera 30 Hz (`~1,2 ms/frame`) di sela inferensi CNN asinkron, dengan gerbang kedalaman 3D (`|z_k - z_ref| ≤ 0,34 m`) yang otomatis menolak aliran optik pejalan kaki pengganggu saat *crowd crossing*.
2. **6-State Hierarchical Target Lifecycle FSM (`crowd_tracker.py`):**
   - `STANDBY` (pelepasan target eksplisit tanpa *auto-relock*), `UNLOCKED` (siaga dengan *anti-relock cooldown* `3,5 s`), `ACQUIRING`, `LOCKED` (Kalman 2D `odom` + Hungarian + 2-Part HSV + *Occlusion Freeze*), `PREDICT`, dan `SEARCHING` (*Active Target Recovery*).
3. **Velocity-Feedforward Pursuit, Active LKP/Pan Search, & Deadzone Compensation (`safe_follower_node.py`):**
   - Menggabungkan *velocity feedforward* Kalman target dengan kompensasi *deadzone* motor M5Stack (`MOTOR_MIN_PWM = 38`, `TRACK_WIDTH = 0,230 m`).
   - Saat target keluar FOV / berbelok di tikungan, robot mendekati *Last-Known-Position* (`SEARCH_LKP`) lalu melakukan sapuan rotasi terarah (`SEARCH_SCAN`) ke arah keluar terakhir hingga ter-*Re-ID* atau *auto-release* bersih.
   - Dikawal 360° oleh **2D LiDAR Swept-Corridor Obstacle Avoidance** (`lidar_avoidance.py`) dengan *Elliptical Target Masking* (`0,62 × 0,42 m`) dan batas defleksi FOV kamera (`≤ 28,6°`).

## Pengoperasian di NVIDIA Jetson Xavier NX

```bash
sudo systemctl stop rama-navigation.service

cd ~/rama_nav_ws/src/rama_vision_follow
git fetch origin && git reset --hard origin/main

cd ~/rama_nav_ws
colcon build --packages-select rama_vision_follow --symlink-install
source install/setup.bash

# Jalankan Mode 3 Penuh (D435 30Hz + Dual-Rate Tracking + Active Search + 2D LiDAR Avoidance)
ros2 launch rama_vision_follow d435_crowd_follow_launch.py
```

### Layanan Kontrol Siklus Hidup Target (Runtime CLI / Foxglove / Dashboard)
```bash
# 1. Kunci target di depan kamera sekarang (atau pindah ke orang berikutnya di keramaian!)
ros2 service call /human_detection/lock_target std_srvs/srv/Trigger "{}"

# 2. Lepaskan target sepenuhnya ke mode STANDBY (robot berhenti & TIDAK mengunci lagi)
ros2 service call /human_detection/release_target std_srvs/srv/Trigger "{}"

# 3. Lepas target saat ini (cooldown 3.5 detik) & cari target baru secara otomatis (UNLOCKED)
ros2 service call /human_detection/reset_lock std_srvs/srv/Trigger "{}"

# 4. Aktifkan / matikan mode Auto-Lock Engagement
ros2 service call /human_detection/set_auto_lock std_srvs/srv/SetBool "{data: true}"

# 5. Jeda / lanjutkan aktuasi motor roda
ros2 service call /follower/set_enabled std_srvs/srv/SetBool "{data: false}"
ros2 service call /follower/set_enabled std_srvs/srv/SetBool "{data: true}"
```
