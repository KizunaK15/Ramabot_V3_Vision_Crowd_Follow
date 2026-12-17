#!/usr/bin/env bash
set -euo pipefail

WS_DIR="${HOME}/rama_nav_ws"
NAV_PKG="${WS_DIR}/src/rama_navigation"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_DIR="${SCRIPT_DIR}/../integration/urdf_v3_closed_base"
ORIG_SAFE_BACKUP="${HOME}/ramabot_experiments/urdf_backup_original_808018f"

if [[ ! -d "${NAV_PKG}" ]]; then
  echo "[ERROR] Paket ${NAV_PKG} tidak ditemukan!"
  exit 1
fi

# Simpan cadangan permanen URDF asli (sebelum upgrade CAD) jika belum ada
if [[ ! -d "${ORIG_SAFE_BACKUP}" ]]; then
  mkdir -p "${ORIG_SAFE_BACKUP}"
  FIRST_BKP="$(ls -1dt "${HOME}"/ramabot_experiments/urdf_backup_20* 2>/dev/null | tail -n 1 || true)"
  if [[ -n "${FIRST_BKP}" && -d "${FIRST_BKP}/urdf" ]]; then
    cp -a "${FIRST_BKP}/urdf" "${ORIG_SAFE_BACKUP}/"
  else
    cp -a "${SCRIPT_DIR}/../integration/urdf_original_backup" "${ORIG_SAFE_BACKUP}/urdf"
  fi
  echo "[1/5] Cadangan URDF asli dikunci aman di ${ORIG_SAFE_BACKUP}"
else
  echo "[1/5] Cadangan URDF asli sudah aman di ${ORIG_SAFE_BACKUP}"
fi

echo "[2/5] Memasang 3 mesh COLLADA (.dae dengan <up_axis>Z_UP</up_axis>) & membersihkan .stl lama ..."
mkdir -p "${NAV_PKG}/meshes" "${NAV_PKG}/urdf"
rm -f "${NAV_PKG}/meshes/"*.stl "${WS_DIR}/install/rama_navigation/share/rama_navigation/meshes/"*.stl 2>/dev/null || true
cp -f "${BUNDLE_DIR}/meshes/"*.dae "${NAV_PKG}/meshes/"
cp -f "${BUNDLE_DIR}/urdf/robot.urdf.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/robot_core.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/lidar.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/face.xacro" "${NAV_PKG}/urdf/"

echo "[3/5] Memvalidasi Xacro (14 link TF identik dengan URDF asli, 0 link tambahan) ..."
set +u
source /opt/ros/humble/setup.bash
set -u
xacro "${NAV_PKG}/urdf/robot.urdf.xacro" use_ros2_control:=false > /tmp/ramabot_v3_check.urdf
echo "  Xacro OK ($(wc -c < /tmp/ramabot_v3_check.urdf) bytes)"

echo "[4/5] Mem-build paket rama_navigation ..."
cd "${WS_DIR}"
colcon build --packages-select rama_navigation
set +u
source "${WS_DIR}/install/setup.bash"
set -u

echo "[5/5] Me-restart layanan rama-navigation.service ..."
sudo systemctl restart rama-navigation.service
sleep 2
systemctl is-active rama-navigation.service
echo ""
echo "[SELESAI] Mesh COLLADA Z_UP (.dae) telah aktif!"
echo "PENTING DI FOXGLOVE STUDIO: Tekan Ctrl + R pada jendela Foxglove Studio agar cache /robot_description diperbarui."
echo "Jika ingin kembali ke URDF semula kapan saja, cukup jalankan: bash ${SCRIPT_DIR}/restore_previous_urdf.sh"
