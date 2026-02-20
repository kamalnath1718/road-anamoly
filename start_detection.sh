#!/bin/bash
# Pothole Detection Startup Script for Raspberry Pi 5

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "============================================"
echo "Pothole Detection System - Startup"
echo "============================================"
echo ""

# Check if model exists
if ! ls -q best*.onnx >/dev/null 2>&1; then
    echo "[ERROR] No ONNX model found!"
    echo "Please ensure best_slim_v21.onnx or similar exists in this directory"
    exit 1
fi

# Find best model
MODEL=""
for m in best_slim_v21.onnx best_slim.onnx best.onnx; do
    if [ -f "$m" ]; then
        MODEL="$m"
        break
    fi
done

echo "[OK] Found model: $MODEL"
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1)
echo "[OK] Python: $PYTHON_VERSION"

# Check dependencies
echo ""
echo "Checking dependencies..."

DEPS=("cv2" "onnxruntime" "numpy")
for dep in "${DEPS[@]}"; do
    if python3 -c "import $dep" 2>/dev/null; then
        echo "[OK] $dep installed"
    else
        echo "[WARN] $dep not found"
    fi
done

echo ""
echo "============================================"
echo "Starting Detection System..."
echo "============================================"
echo ""

# Run the detector
python3 run_pothole_detector.py "$@"
