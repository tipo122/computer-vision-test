#!/usr/bin/env bash
# Download ONNX models for the Rust vision pipeline.
#
# Usage:
#   ./scripts/download_models.sh [target_dir]
#
# Default target: src-tauri/models/
#
# Models downloaded:
#   1. YOLOv8n (person/object detection) - from Ultralytics
#   2. SCRFD 2.5G with keypoints (face detection) - from InsightFace
#   3. W600K MobileFaceNet (face recognition/ArcFace) - from InsightFace

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
TARGET_DIR="${1:-$PROJECT_DIR/src-tauri/models}"

mkdir -p "$TARGET_DIR"

echo "=== Downloading ONNX models to: $TARGET_DIR ==="
echo ""

# ---- YOLOv8n ----
YOLO_FILE="$TARGET_DIR/yolov8n.onnx"
if [ -f "$YOLO_FILE" ]; then
    echo "[OK] YOLOv8n already exists: $YOLO_FILE"
else
    echo "[1/3] Downloading YOLOv8n..."
    echo ""
    echo "  YOLOv8n requires exporting from the ultralytics package."
    echo "  Run the following Python commands:"
    echo ""
    echo "    pip install ultralytics"
    echo "    python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=640)\""
    echo "    mv yolov8n.onnx $YOLO_FILE"
    echo ""

    # Try downloading a pre-exported version from HuggingFace
    if command -v curl &> /dev/null; then
        echo "  Attempting to download pre-exported model..."
        curl -L -o "$YOLO_FILE" \
            "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8n.onnx" 2>/dev/null \
            && echo "  [OK] Downloaded YOLOv8n" \
            || echo "  [SKIP] Auto-download failed. Please export manually."
    fi
fi

# ---- SCRFD ----
SCRFD_FILE="$TARGET_DIR/scrfd_2.5g_bnkps.onnx"
if [ -f "$SCRFD_FILE" ]; then
    echo "[OK] SCRFD already exists: $SCRFD_FILE"
else
    echo "[2/3] Downloading SCRFD 2.5G with keypoints..."
    echo ""
    echo "  Download from InsightFace model zoo:"
    echo "    https://github.com/deepinsight/insightface/tree/master/detection/scrfd"
    echo ""
    echo "  Direct link (OneDrive):"
    echo "    https://onedrive.live.com/?id=4A83B6B633B029CC%215542"
    echo ""
    echo "  After downloading, place at: $SCRFD_FILE"
    echo ""

    # Try downloading from a known mirror
    if command -v curl &> /dev/null; then
        echo "  Attempting auto-download..."
        curl -L -o "$SCRFD_FILE" \
            "https://huggingface.co/fireicewolf/insightface-onnx/resolve/main/det/scrfd_2.5g_bnkps.onnx" 2>/dev/null \
            && echo "  [OK] Downloaded SCRFD" \
            || echo "  [SKIP] Auto-download failed. Please download manually."
    fi
fi

# ---- ArcFace MobileFaceNet ----
ARCFACE_FILE="$TARGET_DIR/w600k_mbf.onnx"
if [ -f "$ARCFACE_FILE" ]; then
    echo "[OK] ArcFace already exists: $ARCFACE_FILE"
else
    echo "[3/3] Downloading ArcFace MobileFaceNet (w600k)..."
    echo ""
    echo "  Download from InsightFace model zoo:"
    echo "    https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch"
    echo ""
    echo "  After downloading, place at: $ARCFACE_FILE"
    echo ""

    if command -v curl &> /dev/null; then
        echo "  Attempting auto-download..."
        curl -L -o "$ARCFACE_FILE" \
            "https://huggingface.co/fireicewolf/insightface-onnx/resolve/main/rec/w600k_mbf.onnx" 2>/dev/null \
            && echo "  [OK] Downloaded ArcFace" \
            || echo "  [SKIP] Auto-download failed. Please download manually."
    fi
fi

echo ""
echo "=== Model check ==="
for f in "$YOLO_FILE" "$SCRFD_FILE" "$ARCFACE_FILE"; do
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
