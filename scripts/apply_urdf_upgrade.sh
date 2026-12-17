#!/usr/bin/env bash
set -euo pipefail

WS_DIR="${HOME}/rama_nav_ws"
NAV_PKG="${WS_DIR}/src/rama_navigation"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_DIR="${SCRIPT_DIR}/../integration/urdf_v3_closed_base"
STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR="${HOME}/ramabot_experiments/urdf_backup_${STAMP}"

if [[ ! -d "${NAV_PKG}" ]]; then
  echo "[ERROR] Paket ${NAV_PKG} tidak ditemukan!"
  exit 1
fi

echo "[1/5] Mencadangkan URDF & meshes lama ke ${BACKUP_DIR} ..."
mkdir -p "${BACKUP_DIR}"
cp -a "${NAV_PKG}/urdf" "${BACKUP_DIR}/" 2>/dev/null || true
cp -a "${NAV_PKG}/meshes" "${BACKUP_DIR}/" 2>/dev/null || true

echo "[2/5] Memasang mesh CAD 3D (.stl) base bawah tertutup plat biru & sensor ..."
mkdir -p "${NAV_PKG}/meshes" "${NAV_PKG}/urdf"
cp -f "${BUNDLE_DIR}/meshes/"*.stl "${NAV_PKG}/meshes/"
cp -f "${BUNDLE_DIR}/urdf/robot.urdf.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/robot_core.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/lidar.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/face.xacro" "${NAV_PKG}/urdf/"

echo "[3/5] Memastikan foxglove_bridge mendukung QoS Best-Effort (/scan & /unilidar) di semua mode ..."
python3 - <<'PY'
import glob, os
nav_launch = os.path.expanduser("~/rama_nav_ws/src/rama_navigation/launch")
for p in glob.glob(os.path.join(nav_launch, "robot_bringup*.py")):
    with open(p, "r", encoding="utf-8") as f:
        s = f.read()
    if "best_effort_qos_topic_whitelist" not in s and '"send_buffer_limit": 10000000,' in s:
        s = s.replace(
            '"send_buffer_limit": 10000000,',
            '"send_buffer_limit": 10000000,\n            "best_effort_qos_topic_whitelist": ["(/scan.*)|(/camera/.*)|(/unilidar/.*)"],'
        )
        with open(p, "w", encoding="utf-8") as f:
            f.write(s)
        print(f"  Updated QoS whitelist in {os.path.basename(p)}")
PY

echo "[4/5] Memvalidasi sintaks Xacro & kompilasi paket rama_navigation ..."
set +u
source /opt/ros/humble/setup.bash
set -u
xacro "${NAV_PKG}/urdf/robot.urdf.xacro" use_ros2_control:=false > /tmp/ramabot_v3_check.urdf
echo "  Xacro OK ($(wc -c < /tmp/ramabot_v3_check.urdf) bytes generated)"

cd "${WS_DIR}"
colcon build --packages-select rama_navigation
set +u
source "${WS_DIR}/install/setup.bash"
set -u

echo "[5/5] Memuat ulang layanan rama-navigation.service ..."
sudo systemctl restart rama-navigation.service
sleep 2
systemctl is-active rama-navigation.service
echo "[SELESAI] URDF baru RAMA 3.0 (base bawah tertutup plat biru, 0 perubahan kalibrasi TF) telah aktif!"
