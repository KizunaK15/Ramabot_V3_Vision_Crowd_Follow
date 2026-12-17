# RAMABOT V3 — Mode 3: Intel RealSense D435-Only Human Following & Crowd Tracking

Repositori terpisah dan modular (`rama_vision_follow`, ROS 2 Humble `ament_python`) untuk **Mode 3 RAMABOT V3**: pengikutan manusia (*person-following*) murni menggunakan kamera RGB-D **Intel RealSense D435** (tanpa LiDAR/Nav2) dengan fitur **Multi-Object Crowd Tracking (anti *ID-switch*)**, **D435-Only Depth Obstacle Shield**, dan **akselerasi GPU TensorRT FP16** pada **NVIDIA Jetson Xavier NX (`MODE_15W_6CORE`)**.

## Arsitektur Pipeline

```mermaid
flowchart LR
    D435["Intel RealSense D435<br/>424×240 @ 15 Hz (Aligned Depth)"] --> DET["YOLOv8PersonBackend<br/>TensorRT FP16 -> ORT CUDA -> CPU"]
    DET --> TRK["CrowdTracker (frame odom)<br/>Kalman 2D + Hungarian + Multi-Part HSV Re-ID<br/>Occlusion Freeze & Re-ID Gallery"]
    D435 --> SHD["DepthObstacleShield (< 2 ms)<br/>3-Zone L/C/R (target-masked)"]
    TRK -->|"/human_detection/target_pose (odom)"| FOL["SafeFollowerNode (20 Hz)<br/>Odometry-Compensated + Reactive Depth Avoid"]
    SHD -->|"/human_detection/obstacle_clearance"| FOL
    FOL -->|"/cmd_vel"| BR["mapping_odom_bridge.py<br/>M5Stack Core Grey (/dev/m5stack)"]
    BR -->|"TF odom -> base_footprint"| TRK
    BR -->|"TF odom -> base_footprint"| FOL
```

## Peningkatan Kunci atas Prototipe Sebelumnya (`ramabot_vision_nav` & `rama_follow`)
1. **Akselerasi GPU Volta Jetson Xavier NX (TensorRT FP16):** Memanfaatkan GPU Volta 384-core yang sebelumnya idle (`GR3D = 0%`), menurunkan latensi inferensi dari `~350 ms` (CPU) menjadi `~8–15 ms` (15 FPS penuh) dengan fallback otomatis ke ONNX Runtime CUDA/CPU.
2. **Multi-Object Crowd Tracking Sejati (`crowd_tracker.py`):** Melacak seluruh individu di keramaian secara simultan dengan Kalman Filter 2D di frame `odom`, asosiasi optimal **Hungarian (`linear_sum_assignment`)**, **Multi-Part HSV Re-ID** (torso atas + bawah), serta **Occlusion Freeze** (`IoU > 0.15`) tanpa bypass kemiripan warna saat *crossing* jarak dekat.
3. **D435-Only 3-Zone Depth Obstacle Shield (`depth_safety.py`):** Menjamin keselamatan navigasi tanpa LiDAR melalui sampling vektorisasi NumPy `< 2 ms` (zona Kiri/Tengah/Kanan, $Z \in [0.22, 1.50]\text{ m}$) yang otomatis mem-masking *bounding box* target terkunci.
4. **Integrasi Bersih dengan RAMABOT V3:** Menggunakan `mapping_odom_bridge.py` (`/dev/m5stack` @ 115200 bps) dan siap disambungkan sebagai **Mode 3 (`VISION_D435`)** pada Web Dashboard HTTPS `:8080`.

## Instalasi & Build di NVIDIA Jetson Xavier NX

```bash
# 1. Dependensi ROS 2 Humble & Python
sudo apt update && sudo apt install -y \
  ros-humble-realsense2-camera ros-humble-cv-bridge \
  python3-opencv python3-scipy python3-pycuda

# 2. Clone ke workspace aktif RAMABOT V3
cd ~/rama_nav_ws/src
git clone https://github.com/KizunaK15/Ramabot_V3_Vision_Crowd_Follow.git rama_vision_follow

# 3. Bangun TensorRT FP16 engine langsung di Jetson Xavier NX (~2-4 menit sekali saja)
bash ~/rama_nav_ws/src/rama_vision_follow/scripts/build_trt_engine.sh

# 4. Build paket ROS 2
cd ~/rama_nav_ws
colcon build --packages-select rama_vision_follow --symlink-install
source install/setup.bash
```

## Pengoperasian
> Hentikan `rama-navigation.service` sementara (`sudo systemctl stop rama-navigation.service`) sebelum menjalankan secara standalone agar `/dev/m5stack` tidak bentrok.

```bash
# 1. Uji aman (robot diam — cek FPS, TensorRT, crowd ID, & depth clearance di Foxglove :8765)
ros2 launch rama_vision_follow d435_crowd_follow_launch.py cam_x:=0.10 cam_z:=1.25 cam_pitch_deg:=15

# 2. Mode aktif (robot bergerak mengikuti target terkunci dengan depth obstacle shield)
ros2 launch rama_vision_follow d435_crowd_follow_launch.py follower:=true cam_x:=0.10 cam_z:=1.25 cam_pitch_deg:=15

# Reset kunci target secara manual
ros2 service call /human_detection/reset_lock std_srvs/srv/Trigger
```
