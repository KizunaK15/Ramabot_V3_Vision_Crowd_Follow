#!/usr/bin/env bash
# Integrasi Satu-Perintah Mode 3 (Vision D435 Crowd Follow + 2D LiDAR Avoidance)
# ke dalam layanan terpadu RAMABOT V3 (room_nav_dashboard.py HTTPS :8080 & rama-navigation.service).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VISION_REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WS_DIR="${HOME}/rama_nav_ws"
RAMA_NAV_DIR="${WS_DIR}/src/rama_navigation"
TARGET_DASHBOARD="${RAMA_NAV_DIR}/scripts/room_nav_dashboard.py"
NEW_DASHBOARD="${VISION_REPO_DIR}/integration/room_nav_dashboard.py"
BACKUP_DIR="${HOME}/ramabot_experiments/config_backups"

if [[ ! -f "${NEW_DASHBOARD}" ]]; then
  echo "[ERROR] Berkas ${NEW_DASHBOARD} tidak ditemukan."
  exit 1
fi
if [[ ! -d "${RAMA_NAV_DIR}" ]]; then
  echo "[ERROR] Paket rama_navigation tidak ditemukan di ${RAMA_NAV_DIR}."
  exit 1
fi

echo "[1/4] Membuat cadangan room_nav_dashboard.py lama..."
mkdir -p "${BACKUP_DIR}"
if [[ -f "${TARGET_DASHBOARD}" && ! -f "${BACKUP_DIR}/room_nav_dashboard.py.bak_2mode" ]]; then
  cp -a "${TARGET_DASHBOARD}" "${BACKUP_DIR}/room_nav_dashboard.py.bak_2mode"
  echo "      Backup disimpan di: ${BACKUP_DIR}/room_nav_dashboard.py.bak_2mode"
fi

echo "[2/4] Memasang Web Dashboard Terpadu 3-Mode (4D / 2D / Vision D435)..."
cp -f "${NEW_DASHBOARD}" "${TARGET_DASHBOARD}"
chmod +x "${TARGET_DASHBOARD}"

echo "[3/4] Membangun paket rama_vision_follow & rama_navigation di ${WS_DIR}..."
set +u
source /opt/ros/humble/setup.bash
set -u
cd "${WS_DIR}"
colcon build --packages-select rama_vision_follow rama_navigation --symlink-install

echo "[4/4] Mengaktifkan kembali layanan systemd rama-navigation.service..."
sudo systemctl daemon-reload
sudo systemctl restart rama-navigation.service
sleep 2
systemctl status rama-navigation.service --no-pager -l | head -n 18

echo ""
echo "=================================================================="
echo "[SUKSES] Integrasi 3-Mode RAMABOT V3 Aktif!"
echo "Buka Web Dashboard HTTPS :8080 -> pilih dropdown MODE SENSOR:"
echo "  1) 4D LiDAR (Unitree L1 + 3D ICP)"
echo "  2) 2D LiDAR (RPLidar A2M8 + AMCL)"
echo "  3) Mode 3: Vision D435 (Crowd Follow + 2D LiDAR)"
echo "=================================================================="
