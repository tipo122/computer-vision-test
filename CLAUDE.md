# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Development (Tauri desktop app — requires ONNX models)
VISION_MODELS_DIR=$(pwd)/src-tauri/models npm run tauri dev

# Frontend only (browser, no ML inference)
npm run dev

# Production build
npm run tauri build

# Lint / format
npm run lint
npm run lint:fix
npm run format
npm run format:check

# Download ONNX models (required before first run)
./scripts/download_models.sh
```

There are no automated tests. The Rust side can be checked with `cargo check` inside `src-tauri/`.

## Architecture

The app is a Tauri v2 desktop app. All ML inference runs in Rust via ONNX Runtime; the frontend only handles camera capture and result rendering.

**Data flow per frame:**
1. Frontend (`Camera.tsx`) captures a `<video>` frame as base64 JPEG via an offscreen canvas
2. `useRustVision.ts` calls `invoke('process_frame', { imageData })` over Tauri IPC (every 500ms)
3. Rust `VisionPipeline::process_frame()` runs all three models sequentially
4. JSON result (`FrameResult`) is returned and drawn onto a `<canvas>` overlay

**Rust vision pipeline** (`src-tauri/src/vision/`):
- `mod.rs` — `VisionPipeline` orchestrator; each model is optional (skipped if `.onnx` file missing)
- `yolo.rs` — YOLOv8n person detection; letterbox resize → inference → NMS → person-class filter
- `face.rs` — SCRFD face detection; anchor-based decode across 3 strides (8/16/32); outputs 5-point landmarks
- `gaze.rs` — Landmark-based head pose estimation (yaw/pitch/roll); looking-at-camera threshold is 0.55
- `recognize.rs` — ArcFace MobileFaceNet; similarity-transform alignment → 512-dim embedding → cosine distance (match threshold 0.4)
- `preprocess.rs` — Shared image utilities: base64 decode, letterbox resize, CHW tensor conversion, NMS, affine warp (bilinear)
- `types.rs` — Shared structs (`BBox`, `FaceDetection`, `FaceWithGaze`, `FrameResult`, `RegisteredFace`, etc.)

**Tauri IPC commands** (defined in `src-tauri/src/lib.rs`):
| Command | Purpose |
|---|---|
| `vision_status` | Returns which models loaded and their directory |
| `process_frame` | Runs full pipeline on one base64 JPEG |
| `register_face_rust` | Detects first face, extracts embedding, persists to disk |
| `load_faces_rust` | Loads `registered_faces.json` into the in-memory pipeline |
| `save_faces` / `load_faces` | Raw JSON read/write for the face store |

**Model resolution:** `VISION_MODELS_DIR` env var takes priority; falls back to `<app_data_dir>/models`. In development, always set the env var to point at `src-tauri/models/`.

**Frontend** (`src/`):
- `useRustVision.ts` is the single hook that owns all Tauri IPC calls; old hooks (`useObjectDetection`, `useGazeDetection`, `useFaceRecognition`) are dead code from the pre-Rust era
- `App.tsx` composes `Camera`, `DetectionLog`, and `FaceRegistration`
- Registered faces are persisted at `{app_data_dir}/registered_faces.json`

## Key constraints

- ONNX model files live in `src-tauri/models/` and are `.gitignore`d — run `download_models.sh` after cloning
- The pipeline is behind a `Mutex<VisionPipeline>` in Tauri state; all commands acquire the same lock, so inference is single-threaded
- `ort` is pinned to `2.0.0-rc.12` (pre-release); API may differ from stable docs
