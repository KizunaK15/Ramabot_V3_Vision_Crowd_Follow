#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(cd "${SCRIPT_DIR}/../models" && pwd)"
ONNX_FILE="${MODEL_DIR}/yolov8n_192x320.onnx"
ENGINE_FILE="${MODEL_DIR}/yolov8n_fp16.engine"

TRTEXEC="/usr/src/tensorrt/bin/trtexec"
if command -v trtexec >/dev/null 2>&1; then
  TRTEXEC="$(command -v trtexec)"
fi

if [[ ! -x "${TRTEXEC}" ]]; then
  echo "[INFO] trtexec belum terpasang pada L4T dasar; sistem otomatis memakai Dual-Rate 30Hz Depth-Gated KLT + ONNX 192x320 (1.3 GFLOPs)."
  exit 0
fi

echo "[INFO] Mengompilasi TensorRT FP16 engine (192x320) di GPU Volta Jetson Xavier NX..."
"${TRTEXEC}" \
  --onnx="${ONNX_FILE}" \
  --saveEngine="${ENGINE_FILE}" \
  --fp16 \
  --workspace=512
echo "[OK] Engine tersimpan: ${ENGINE_FILE}"
