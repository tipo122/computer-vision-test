use std::fs;
use std::path::PathBuf;
use tauri::Manager;

fn faces_path(app: &tauri::AppHandle) -> PathBuf {
    let dir = app.path().app_data_dir().expect("failed to get app data dir");
    fs::create_dir_all(&dir).ok();
    dir.join("registered_faces.json")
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![save_faces, load_faces])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
