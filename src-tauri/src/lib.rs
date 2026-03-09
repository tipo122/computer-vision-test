mod vision;

use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::Manager;

use vision::types::{FrameResult, RegisteredFace};
use vision::{VisionPipeline, VisionStatus};

struct VisionState {
    pipeline: Mutex<VisionPipeline>,
}

fn faces_path(app: &tauri::AppHandle) -> PathBuf {
    let dir = app
        .path()
        .app_data_dir()
        .expect("failed to get app data dir");
    fs::create_dir_all(&dir).ok();
    dir.join("registered_faces.json")
}

fn models_dir(app: &tauri::AppHandle) -> PathBuf {
    // Check environment variable first (for development)
    if let Ok(dir) = std::env::var("VISION_MODELS_DIR") {
        return PathBuf::from(dir);
    }

    // Default: <app_data_dir>/models
    let dir = app
        .path()
        .app_data_dir()
        .expect("failed to get app data dir")
        .join("models");
    fs::create_dir_all(&dir).ok();
    dir
}

#[tauri::command]
fn save_faces(app: tauri::AppHandle, data: String) -> Result<(), String> {
    let path = faces_path(&app);
    fs::write(&path, data).map_err(|e| e.to_string())
}

#[tauri::command]
fn load_faces(app: tauri::AppHandle) -> Result<String, String> {
    let path = faces_path(&app);
    if path.exists() {
        fs::read_to_string(&path).map_err(|e| e.to_string())
    } else {
        Ok("[]".to_string())
    }
}

/// Get the status of loaded vision models.
#[tauri::command]
fn vision_status(state: tauri::State<'_, VisionState>) -> Result<VisionStatus, String> {
    let pipeline = state.pipeline.lock().map_err(|e| e.to_string())?;
    Ok(pipeline.status())
}

/// Process a video frame through the Rust vision pipeline.
/// Receives a base64-encoded JPEG image and returns all detection results.
#[tauri::command]
fn process_frame(
    state: tauri::State<'_, VisionState>,
    image_data: String,
) -> Result<FrameResult, String> {
    let mut pipeline = state.pipeline.lock().map_err(|e| e.to_string())?;
    pipeline
        .process_frame(&image_data)
        .map_err(|e| e.to_string())
}

/// Register a face from a base64-encoded image.
#[tauri::command]
fn register_face_rust(
    state: tauri::State<'_, VisionState>,
    app: tauri::AppHandle,
    image_data: String,
    name: String,
) -> Result<bool, String> {
    let mut pipeline = state.pipeline.lock().map_err(|e| e.to_string())?;
    let result = pipeline
        .register_face(&image_data, &name)
        .map_err(|e| e.to_string())?;

    // Persist registered faces
    if result {
        let faces = pipeline.registered_faces();
        let json = serde_json::to_string(&faces).map_err(|e| e.to_string())?;
        let path = faces_path(&app);
        fs::write(&path, json).map_err(|e| e.to_string())?;
    }

    Ok(result)
}

/// Load registered faces into the Rust vision pipeline.
#[tauri::command]
fn load_faces_rust(
    state: tauri::State<'_, VisionState>,
    app: tauri::AppHandle,
) -> Result<usize, String> {
    let path = faces_path(&app);
    if !path.exists() {
        return Ok(0);
    }
    let data = fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let faces: Vec<RegisteredFace> = serde_json::from_str(&data).map_err(|e| e.to_string())?;
    let count = faces.len();

    let mut pipeline = state.pipeline.lock().map_err(|e| e.to_string())?;
    pipeline.load_registered_faces(faces);
    Ok(count)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let dir = models_dir(&app.handle());
            println!("[vision] Models directory: {:?}", dir);

            let pipeline = match VisionPipeline::new(&dir) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[vision] Pipeline init error: {}", e);
                    // Create with empty dir so pipeline exists but no models loaded
                    VisionPipeline::new(&dir).unwrap()
                }
            };

            app.manage(VisionState {
                pipeline: Mutex::new(pipeline),
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            save_faces,
            load_faces,
            vision_status,
            process_frame,
            register_face_rust,
            load_faces_rust,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
