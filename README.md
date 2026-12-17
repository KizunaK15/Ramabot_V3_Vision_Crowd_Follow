# RAMABOT V3 — Mode 3: 30 Hz Dual-Rate RGB-D Crowd Tracking & 2D LiDAR Obstacle Avoidance

Repositori penelitian & implementasi **Mode 3 RAMABOT V3** (`rama_vision_follow`, ROS 2 Humble `ament_python`) pada **NVIDIA Jetson Xavier NX (`MODE_15W_6CORE`)**: pengikutan manusia (*person-following*) berbasis kamera **Intel RealSense D435 (`424×240 @ 30 Hz`)** dengan arsitektur **Decoupled Dual-Rate Perception (`> 24–30 FPS`)**, **High-Response Multi-Object Crowd Lock & Re-ID**, serta **RPLIDAR A2M8 2D LiDAR Swept-Corridor Obstacle Avoidance**.

## Keunggulan Teknis Mode 3
1. **Decoupled Dual-Rate Perception (`> 24–30 FPS` pada 15W Edge CPU):**
   - **Aspect-Ratio-Aligned Rectangular CNN (`yolov8n_192x320.onnx`, `1,3 GFLOPs`):** Menghilangkan 43,4% komputasi *letterbox padding* kosong pada citra 16:9 (`424×240`), menghasilkan percepatan inferensi **2,52×** tanpa menurunkan resolusi horizontal objek.
   - **30 Hz 3D Depth-Gated Pyramidal KLT (`rgbd_klt_tracker.py`):** Melacak target di setiap frame 30 Hz (`~1,2–3,0 ms/frame`) di sela inferensi CNN asinkron dengan gerbang kedalaman 3D (`|z_k - z_ref| ≤ 0,34 m`) yang menolak aliran optik pejalan kaki pengganggu saat *crowd crossing*.
2. **High-Response Crowd Lock, Auto-Release, & Target Handover (`crowd_tracker.py`):**
   - Penguncian instan (`2` frame, `< 0,1 s`) dengan 4 kondisi pelepasan & pergantian target otomatis tanpa perlu perintah terminal:
     1. **Active Mover Handover (`4,0 s`):** Target lama diam `< 0,28 m` selama `≥ 4,0 s` dan muncul orang baru yang aktif bergerak / lebih dekat di zona depan → otomatis pindah kunci (`AUTO_SWITCH`).
     2. **Solo Stationary / Seated Timeout (`8,0 s`):** Target duduk/berdiri diam `≥ 8,0 s` → lepas kunci ke `UNLOCKED` dan parkir titik duduk tersebut (`PARKED`, radius `0,45 m`) agar robot tidak mengunci ulang orang yang sedang duduk sampai ia berdiri & berjalan.
     3. **Blocked Path Timeout (`5,0 s`):** Tertahan `LIDAR_STOP` / rintangan rapat `≥ 5,0 s` → lepas kunci otomatis agar bebas berganti ke target di jalur terbuka.
     4. **FOV / Range Exit (`1,8 s` / `1,0 s` dekat):** Target keluar bidang pandang atau `> 3,70 m` → lepas kunci otomatis & siap mengunci target berikutnya.
3. **30 Hz Low-Latency Feedforward Follower + 2D LiDAR Avoidance (`safe_follower_node.py` & `lidar_avoidance.py`):**
   - Loop kendali `30 Hz` dengan filter EMA berlatensi rendah (`α = 0,70`), *velocity feedforward* Kalman, akselerasi/pengereman asimetris tajam, serta kompensasi *deadzone* motor M5Stack (`MOTOR_MIN_PWM = 38`).
   - Penghindaran rintangan 360° berbasis `/scan` RPLIDAR A2M8 dengan *Elliptical Target Masking* (`0,62 × 0,42 m`) dan pencarian 15 koridor sapuan berbatas FOV kamera (`≤ 28,6°`).

## Pengoperasian di NVIDIA Jetson Xavier NX

```bash
sudo systemctl stop rama-navigation.service

cd ~/rama_nav_ws/src/rama_vision_follow
git fetch origin && git reset --hard origin/main

cd ~/rama_nav_ws
colcon build --packages-select rama_vision_follow --symlink-install
source install/setup.bash

ros2 launch rama_vision_follow d435_crowd_follow_launch.py
```

### Kontrol Runtime (Tanpa Restart Launch)
```bash
# Reset penguncian target ke UNLOCKED (otomatis pindah ke orang lain bila ada >=2 orang)
ros2 service call /human_detection/reset_lock std_srvs/srv/Trigger "{}"

# Kunci target paling tengah secara instan / pindah target di keramaian
ros2 service call /human_detection/lock_target std_srvs/srv/Trigger "{}"

# Jeda / lanjutkan gerak roda
ros2 service call /follower/set_enabled std_srvs/srv/SetBool "{data: false}"
ros2 service call /follower/set_enabled std_srvs/srv/SetBool "{data: true}"
```

## Integrasi Terpadu 3-Mode ke Layanan Utama RAMABOT V3 (`HTTPS :8080` & `rama-navigation.service`)

Setelah uji *standalone* selesai, jalankan skrip integrasi satu perintah berikut di Jetson Xavier NX untuk menggabungkan **Mode 1 (`4D LiDAR Unitree L1`)**, **Mode 2 (`2D LiDAR RPLIDAR A2M8`)**, dan **Mode 3 (`Vision D435 Crowd Follow + 2D LiDAR Avoidance`)** ke dalam satu Web Dashboard HTTPS `:8080` (lengkap dengan *live stream* HUD kamera D435 dan panel kalibrasi jarak aman *real-time*):

```bash
cd ~/rama_nav_ws/src/rama_vision_follow
git fetch origin && git reset --hard origin/main
bash scripts/integrate_with_rama_service.sh
```
