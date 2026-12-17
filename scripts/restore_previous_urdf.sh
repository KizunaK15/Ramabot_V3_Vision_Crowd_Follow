#!/usr/bin/env bash
set -euo pipefail

WS_DIR="${HOME}/rama_nav_ws"
NAV_PKG="${WS_DIR}/src/rama_navigation"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIG_SAFE_BACKUP="${HOME}/ramabot_experiments/urdf_backup_original_808018f/urdf"
FALLBACK_ORIG="${SCRIPT_DIR}/../integration/urdf_original_backup"

echo "[1/3] Mengembalikan berkas URDF asli sebelum upgrade CAD ..."
if [[ -d "${ORIG_SAFE_BACKUP}" ]]; then
  cp -f "${ORIG_SAFE_BACKUP}/"*.xacro "${NAV_PKG}/urdf/"
  echo "  Dipulihkan dari ${ORIG_SAFE_BACKUP}"
else
  cp -f "${FALLBACK_ORIG}/"*.xacro "${NAV_PKG}/urdf/"
  echo "  Dipulihkan dari ${FALLBACK_ORIG}"
fi
rm -f "${NAV_PKG}/meshes/"*.dae "${NAV_PKG}/meshes/"*.stl 2>/dev/null || true
rm -rf "${WS_DIR}/install/rama_navigation/share/rama_navigation/meshes" \
       "${WS_DIR}/install/rama_navigation/share/rama_navigation/urdf" \
       "${WS_DIR}/build/rama_navigation/ament_cmake_symlink_install" 2>/dev/null || true

echo "[2/3] Mem-build ulang rama_navigation ..."
set +u
source /opt/ros/humble/setup.bash
set -u
cd "${WS_DIR}"
colcon build --packages-select rama_navigation --symlink-install

echo "[3/3] Me-restart layanan rama-navigation.service ..."
sudo systemctl restart rama-navigation.service
sleep 2
systemctl is-active rama-navigation.service
echo "[SELESAI] URDF telah dikembalikan 100% ke versi semula! Tekan Ctrl + R di Foxglove Studio."
