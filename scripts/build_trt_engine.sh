#!/usr/bin/env bash
# Konversi yolov8n.onnx -> yolov8n_fp16.engine (TensorRT FP16) di NVIDIA Jetson Xavier NX
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(dirname "$SCRIPT_DIR")/models"
ONNX_FILE="${1:-$MODEL_DIR/yolov8n.onnx}"
ENGINE_FILE="${2:-$MODEL_DIR/yolov8n_fp16.engine}"

if [[ ! -f "$ONNX_FILE" ]]; then
  echo "[ERROR] File ONNX tidak ditemukan: $ONNX_FILE"
  exit 1
fi

TRTEXEC=$(command -v trtexec || echo "/usr/src/tensorrt/bin/trtexec")
if [[ ! -x "$TRTEXEC" ]]; then
  echo "[ERROR] trtexec tidak ditemukan. Pastikan JetPack TensorRT terpasang di Jetson."
  exit 1
fi

echo "[INFO] Membangun TensorRT FP16 engine untuk Jetson Xavier NX (Volta 384-Core)..."
"$TRTEXEC" \
  --onnx="$ONNX_FILE" \
  --saveEngine="$ENGINE_FILE" \
  --fp16 \
  --workspace=1024 \
  --minShapes=images:1x3x416x416 \
  --optShapes=images:1x3x416x416 \
  --maxShapes=images:1x3x416x416

echo "[OK] Engine tersimpan di: $ENGINE_FILE"
