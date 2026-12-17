# RAMABOT V3 — Mode 3: 30 Hz Dual-Rate RGB-D Crowd Tracking & 2D LiDAR Obstacle Avoidance

Repositori penelitian & implementasi **Mode 3 RAMABOT V3** (`rama_vision_follow`, ROS 2 Humble `ament_python`) pada **NVIDIA Jetson Xavier NX (`MODE_15W_6CORE`)**: pengikutan manusia (*person-following*) berbasis kamera **Intel RealSense D435 (`424×240 @ 30 Hz`)** dengan arsitektur **Decoupled Dual-Rate Perception (`> 24–30 FPS`)**, **High-Response Multi-Object Crowd Lock & Re-ID**, serta **RPLIDAR A2M8 2D LiDAR Swept-Corridor Obstacle Avoidance**.

## Keunggulan Teknis Mode 3
1. **Decoupled Dual-Rate Perception (`> 24–30 FPS` pada 15W Edge CPU):**
   - **Aspect-Ratio-Aligned Rectangular CNN (`yolov8n_192x320.onnx`, `1,3 GFLOPs`):** Menghilangkan 43,4% komputasi *letterbox padding* kosong pada citra 16:9 (`424×240`), menghasilkan percepatan inferensi **2,52×** tanpa menurunkan resolusi horizontal objek.
   - **30 Hz 3D Depth-Gated Pyramidal KLT (`rgbd_klt_tracker.py`):** Melacak target di setiap frame 30 Hz (`~1,2–3,0 ms/frame`) di sela inferensi CNN asinkron dengan gerbang kedalaman 3D (`|z_k - z_ref| ≤ 0,34 m`) yang menolak aliran optik pejalan kaki pengganggu saat *crowd crossing*.
2. **High-Response Crowd Lock & Re-ID (`crowd_tracker.py`):**
   - Siklus status langsung & responsif: `UNLOCKED` → `ACQUIRING` (`2` frame, `< 0,1 s`) → `LOCKED` → `PREDICT` (`0,9 s`) → `LOST` (`2,6 s`, berhenti maju seketika & menoleh tepat ke arah titik keluar target di `odom` untuk *Re-ID* 1-frame instan).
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
