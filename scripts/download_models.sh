#!/usr/bin/env bash
# Download ONNX models for the Rust vision pipeline.
#
# Usage:
#   ./scripts/download_models.sh [target_dir]
#
# Default target: src-tauri/models/
#
# Models downloaded:
#   1. YOLOv8n (person/object detection) - 12MB
#   2. SCRFD 2.5G (face detection) - 3MB
#   3. W600K MobileFaceNet (face recognition/ArcFace) - 13MB
#   4. MediaPipe Iris Landmark (iris-based gaze) - 2.6MB

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
TARGET_DIR="${1:-$PROJECT_DIR/src-tauri/models}"

mkdir -p "$TARGET_DIR"

echo "=== Downloading ONNX models to: $TARGET_DIR ==="
echo ""

# ---- YOLOv8n ----
YOLO_FILE="$TARGET_DIR/yolov8n.onnx"
if [ -f "$YOLO_FILE" ] && [ "$(wc -c < "$YOLO_FILE")" -gt 1000000 ]; then
    echo "[OK] YOLOv8n already exists: $YOLO_FILE"
else
    echo "[1/3] Downloading YOLOv8n..."
    curl -L --fail -o "$YOLO_FILE" \
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx" \
        && echo "  [OK] Downloaded YOLOv8n" \
        || echo "  [FAIL] Download failed."
fi

# ---- SCRFD ----
SCRFD_FILE="$TARGET_DIR/scrfd_2.5g_bnkps.onnx"
if [ -f "$SCRFD_FILE" ] && [ "$(wc -c < "$SCRFD_FILE")" -gt 1000000 ]; then
    echo "[OK] SCRFD already exists: $SCRFD_FILE"
else
    echo "[2/3] Downloading SCRFD 2.5G..."
    curl -L --fail -o "$SCRFD_FILE" \
        "https://github.com/yakhyo/face-reidentification/releases/download/v0.0.1/det_2.5g.onnx" \
        && echo "  [OK] Downloaded SCRFD" \
        || echo "  [FAIL] Download failed."
fi

# ---- ArcFace MobileFaceNet ----
ARCFACE_FILE="$TARGET_DIR/w600k_mbf.onnx"
if [ -f "$ARCFACE_FILE" ] && [ "$(wc -c < "$ARCFACE_FILE")" -gt 1000000 ]; then
    echo "[OK] ArcFace already exists: $ARCFACE_FILE"
else
    echo "[3/4] Downloading ArcFace MobileFaceNet (w600k)..."
    curl -L --fail -o "$ARCFACE_FILE" \
        "https://github.com/yakhyo/face-reidentification/releases/download/v0.0.1/w600k_mbf.onnx" \
        && echo "  [OK] Downloaded ArcFace" \
        || echo "  [FAIL] Download failed."
fi

# ---- MediaPipe Iris Landmark ----
IRIS_FILE="$TARGET_DIR/iris_landmark.onnx"
if [ -f "$IRIS_FILE" ] && [ "$(wc -c < "$IRIS_FILE")" -gt 1000000 ]; then
    echo "[OK] Iris landmark already exists: $IRIS_FILE"
else
    echo "[4/4] Downloading MediaPipe Iris Landmark..."
    curl -L --fail -o "$IRIS_FILE" \
        "https://raw.githubusercontent.com/keijiro/IrisBarracuda/main/Packages/jp.keijiro.mediapipe.iris/ONNX/iris_landmark_barracuda.onnx" \
        && echo "  [OK] Downloaded Iris Landmark" \
        || echo "  [FAIL] Download failed."
fi

echo ""
echo "=== Model check ==="
for f in "$YOLO_FILE" "$SCRFD_FILE" "$ARCFACE_FILE" "$IRIS_FILE"; do
    if [ -f "$f" ]; then
        SIZE=$(du -h "$f" | cut -f1)
        echo "  [OK] $(basename "$f") ($SIZE)"
    else
        echo "  [MISSING] $(basename "$f")"
    fi
done

echo ""
echo "To use these models during development, set:"
echo "  export VISION_MODELS_DIR=$TARGET_DIR"
echo ""
echo "Or models will be loaded from the app data directory by default."
