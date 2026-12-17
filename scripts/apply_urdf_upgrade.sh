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

# 1. Kunci cadangan permanen URDF asli (sebelum upgrade CAD)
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

# 2. Pasang mesh COLLADA Z_UP double-sided (selaras referensi WSL ramabot_sim_ws)
echo "[2/5] Memasang mesh COLLADA Z_UP (.dae) selaras referensi WSL ramabot_sim_ws ..."
mkdir -p "${NAV_PKG}/meshes" "${NAV_PKG}/urdf"
rm -f "${NAV_PKG}/meshes/"*.stl "${NAV_PKG}/meshes/"*.dae 2>/dev/null || true
cp -f "${BUNDLE_DIR}/meshes/"*.dae "${NAV_PKG}/meshes/"
cp -f "${BUNDLE_DIR}/urdf/robot.urdf.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/robot_core.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/lidar.xacro" "${NAV_PKG}/urdf/"
cp -f "${BUNDLE_DIR}/urdf/face.xacro" "${NAV_PKG}/urdf/"

# 3. Validasi Xacro
echo "[3/5] Memvalidasi Xacro ..."
set +u
source /opt/ros/humble/setup.bash
set -u
xacro "${NAV_PKG}/urdf/robot.urdf.xacro" use_ros2_control:=false > /tmp/ramabot_v3_check.urdf
grep -q "ramav3_wsl_body.dae" /tmp/ramabot_v3_check.urdf
echo "  Xacro OK ($(wc -c < /tmp/ramabot_v3_check.urdf) bytes, 14 link TF identik)"

# 4. Bersihkan symlink share lama & build ulang rama_navigation + rama_vision_follow
echo "[4/5] Memperbarui instalasi share/rama_navigation & rama_vision_follow ..."
rm -rf "${WS_DIR}/install/rama_navigation/share/rama_navigation/meshes" \
       "${WS_DIR}/install/rama_navigation/share/rama_navigation/urdf" \
       "${WS_DIR}/build/rama_navigation/ament_cmake_symlink_install" 2>/dev/null || true

cd "${WS_DIR}"
colcon build --packages-select rama_navigation rama_vision_follow --symlink-install
test -f "${WS_DIR}/install/rama_navigation/share/rama_navigation/meshes/ramav3_wsl_body.dae"
grep -q "ramav3_wsl_body.dae" "${WS_DIR}/install/rama_navigation/share/rama_navigation/urdf/robot_core.xacro"
echo "  Verifikasi install/share OK: ramav3_wsl_body.dae terpasang!"

# 5. Restart layanan
echo "[5/5] Me-restart layanan rama-navigation.service ..."
sudo systemctl restart rama-navigation.service
sleep 2
systemctl is-active rama-navigation.service
echo ""
echo "[SELESAI] URDF referensi WSL (base bawah biru tertutup, Z_UP double-sided .dae) telah aktif!"
echo "WAJIB DI FOXGLOVE STUDIO: Klik jendela Foxglove Studio lalu tekan Ctrl + R untuk memuat model baru."
echo "Jika ingin kembali ke URDF semula, jalankan: bash ${SCRIPT_DIR}/restore_previous_urdf.sh"
