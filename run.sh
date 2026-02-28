#!/bin/bash
# ============================================
# Facenet Training Pipeline - Run Script
# Usage: ./run.sh [extract|train|recognize]
# ============================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/venv/bin/python3"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "[ERROR] Virtual environment not found."
    echo "Please run: python3 -m venv venv && venv/bin/pip install -r requirements.txt"
    exit 1
fi

ACTION="${1:-help}"

case "$ACTION" in
    extract)
        echo "[STEP 1] Extracting frames from videos..."
        "$VENV_PYTHON" "$SCRIPT_DIR/extract_frames.py"
        ;;
    train)
        echo "[STEP 2] Training embeddings..."
        "$VENV_PYTHON" "$SCRIPT_DIR/train.py"
        ;;
    recognize)
        echo "[STEP 3] Starting real-time recognition..."
        "$VENV_PYTHON" "$SCRIPT_DIR/recognize.py"
        ;;
    all)
        echo "[FULL PIPELINE] Running all steps..."
        "$VENV_PYTHON" "$SCRIPT_DIR/extract_frames.py"
        "$VENV_PYTHON" "$SCRIPT_DIR/train.py"
        "$VENV_PYTHON" "$SCRIPT_DIR/recognize.py"
        ;;
    help|*)
        echo ""
        echo "Usage: ./run.sh [command]"
        echo ""
        echo "Commands:"
        echo "  extract    - Extract frames from videos/video1.mp4 and videos/video2.mp4"
        echo "  train      - Train embeddings from dataset/images/<Person>/ folders"
        echo "  recognize  - Start live webcam recognition"
        echo "  all        - Run full pipeline (extract → train → recognize)"
        echo ""
        ;;
esac
