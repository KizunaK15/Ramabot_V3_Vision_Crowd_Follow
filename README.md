# RAMABOT V3 — Mode 3: Intel RealSense D435 Human Following (Crowd Tracking) + 2D LiDAR Obstacle Avoidance

Repositori modular (`rama_vision_follow`, ROS 2 Humble `ament_python`) untuk **Mode 3 RAMABOT V3**: sistem pengikut manusia (*human-following*) dengan **gerak pengejaran 100% dari pembacaan kamera RGB-D Intel RealSense D435** (*Multi-Object Crowd Tracking* anti-*ID-switch*) yang dikombinasikan dengan **RPLIDAR A2M8 2D LiDAR murni sebagai penghindaran rintangan reaktif 360°** (tanpa peta statis, tanpa AMCL, tanpa Nav2), teroptimasi untuk **NVIDIA Jetson Xavier NX (`MODE_15W_6CORE`)**.

## Arsitektur Pipeline

```mermaid
flowchart LR
    D435["Intel RealSense D435<br/>424×240 @ 15 Hz (Aligned Depth)"] --> DET["Async YOLOv8n 320×320<br/>2.2 GFLOPs (ORT / TRT FP16)"]
    DET --> TRK["CrowdTracker (frame odom)<br/>Kalman 2D + Hungarian + 2-Part HSV Re-ID<br/>Occlusion Freeze & Re-ID Gallery"]
    D435 --> SHD["DepthObstacleShield (< 2 ms)<br/>Proteksi Overhang 3D"]
    LIDAR["RPLIDAR A2M8 (/dev/rplidar)<br/>scan_body_filter -> /scan"] --> AVOID["LidarObstacleAvoidance<br/>Elliptical Target Masking +<br/>15-Corridor FOV-Clamped Gap Steering"]
    TRK -->|"/human_detection/target_pose (100% Gerak Kamera)"| FOL["SafeFollowerNode (20 Hz)<br/>Camera Pursuit + 2D LiDAR Avoidance"]
    SHD -->|"/human_detection/obstacle_clearance"| FOL
    AVOID --> FOL
    FOL -->|"/cmd_vel"| BR["mapping_odom_bridge.py<br/>M5Stack Core Grey (/dev/m5stack)"]
    BR -->|"TF odom -> base_footprint"| TRK
    BR -->|"TF odom -> base_footprint"| FOL
```

## Keunggulan Teknis Mode 3
1. **Gerak Penuh dari Kamera D435 + Multi-Object Crowd Tracking (`crowd_tracker.py`):** Melacak seluruh individu di keramaian secara simultan di frame `odom` menggunakan Kalman Filter 2D, asosiasi global **Hungarian (`linear_sum_assignment`)**, ciri warna **2-Part HSV** (torso atas + bawah), serta **Occlusion Freeze** (`IoU > 0.15`).
2. **2D LiDAR Murni sebagai Obstacle Avoidance Reaktif (`lidar_avoidance.py`):**
   - Mentransformasikan `/scan` secara eksak menggunakan matriks TF URDF (`base_footprint <- laser_frame`).
   - **Elliptical Target Masking (`0.62 m × 0.42 m`):** Menghapus pantulan sinar LiDAR pada kaki target yang sedang diikuti agar tidak pernah memicu pengereman palsu, sambil tetap mendeteksi kursi, kusen pintu, atau orang lain (*crowd crossing*) yang melintas di depan robot.
   - **15-Corridor FOV-Clamped Gap Steering:** Mencari celah bebas selebar bodi robot (`0.62 m` koridor sapuan untuk bodi fisik `0.57 × 0.50 m`) dengan batas defleksi sudut `≤ 28,6°` terhadap arah target sehingga robot dapat mengelilingi rintangan **tanpa membuat target keluar dari FOV kamera D435 (`69°`)**.
3. **Optimasi Komputasi Jetson Xavier NX (`MODE_15W_6CORE`):** Model ringan `yolov8n_320.onnx` (`2,2 GFLOPs`), *Dedicated Async Latest-Frame Worker Thread* (*zero queue lag*), dan *Lazy Depth Conversion*.

## Pengoperasian di NVIDIA Jetson Xavier NX

```bash
# Hentikan service navigasi utama sementara saat uji standalone agar port serial tidak bentrok
sudo systemctl stop rama-navigation.service

cd ~/rama_nav_ws/src/rama_vision_follow
git fetch origin && git reset --hard origin/main

cd ~/rama_nav_ws
colcon build --packages-select rama_vision_follow --symlink-install
source install/setup.bash

# 1. Jalankan Mode 3 Penuh (Gerak Kamera D435 + Obstacle Avoidance 2D LiDAR RPLIDAR A2M8 aktif)
ros2 launch rama_vision_follow d435_crowd_follow_launch.py

# 2. Opsional: Uji statis tanpa menggerakkan motor
ros2 launch rama_vision_follow d435_crowd_follow_launch.py follower:=false
```

### Kontrol Runtime (Tanpa Restart Launch)
```bash
# Reset penguncian target manusia (kembali ke UNLOCKED)
ros2 service call /human_detection/reset_lock std_srvs/srv/Trigger "{}"

# Pause / Resume gerak motor sementara
ros2 service call /follower/set_enabled std_srvs/srv/SetBool "{data: false}"
ros2 service call /follower/set_enabled std_srvs/srv/SetBool "{data: true}"
```
