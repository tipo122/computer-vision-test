use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize)]
pub struct PersonDetection {
    /// [x, y, w, h] in pixel coordinates
    pub bbox: [f32; 4],
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct FaceDetection {
    /// [x, y, w, h] in pixel coordinates
    pub bbox: [f32; 4],
    pub score: f32,
    /// 5 keypoints: left_eye, right_eye, nose, left_mouth, right_mouth
    pub landmarks: [[f32; 2]; 5],
}

#[derive(Debug, Clone, Serialize)]
pub struct GazeResult {
    pub is_looking_at_camera: bool,
    pub confidence: f32,
    pub debug: GazeDebug,
}

#[derive(Debug, Clone, Serialize)]
pub struct GazeDebug {
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub head_roll: f32,
    pub iris_offset_x: f32,
    pub iris_offset_y: f32,
    pub iris_available: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FaceWithGaze {
    pub bbox: [f32; 4],
    pub gaze: GazeResult,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecognitionResult {
    pub name: String,
    pub distance: f32,
    pub bbox: [f32; 4],
}

#[derive(Debug, Clone, Serialize)]
pub struct FrameResult {
    pub persons: Vec<PersonDetection>,
    pub faces: Vec<FaceWithGaze>,
    pub recognitions: Vec<RecognitionResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredFace {
    pub name: String,
    pub embedding: Vec<f32>,
}
