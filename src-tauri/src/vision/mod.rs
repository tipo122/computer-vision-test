pub mod face;
pub mod gaze;
pub mod iris;
pub mod preprocess;
pub mod recognize;
pub mod types;
pub mod yolo;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use self::face::FaceDetector;
use self::gaze::estimate_gaze;
use self::iris::IrisDetector;
use self::recognize::FaceRecognizer;
use self::types::*;
use self::yolo::YoloDetector;

pub struct VisionPipeline {
    person_detector: Option<YoloDetector>,
    face_detector: Option<FaceDetector>,
    iris_detector: Option<IrisDetector>,
    face_recognizer: Option<FaceRecognizer>,
    models_dir: PathBuf,
}

impl VisionPipeline {
    /// Initialize the pipeline. Each model is optional - if the file doesn't exist, that
    /// detection stage is skipped.
    pub fn new(models_dir: &Path) -> Result<Self> {
        let yolo_path = models_dir.join("yolov8n.onnx");
        let scrfd_path = models_dir.join("scrfd_2.5g_bnkps.onnx");
        let iris_path = models_dir.join("iris_landmark.onnx");
        let arcface_path = models_dir.join("w600k_mbf.onnx");

        let person_detector = if yolo_path.exists() {
            match YoloDetector::new(&yolo_path) {
                Ok(d) => {
                    println!("[vision] YOLOv8n loaded from {:?}", yolo_path);
                    Some(d)
                }
                Err(e) => {
                    eprintln!("[vision] Failed to load YOLOv8n: {}", e);
                    None
                }
            }
        } else {
            eprintln!("[vision] YOLOv8n model not found at {:?}", yolo_path);
            None
        };

        let face_detector = if scrfd_path.exists() {
            match FaceDetector::new(&scrfd_path) {
                Ok(d) => {
                    println!("[vision] SCRFD loaded from {:?}", scrfd_path);
                    Some(d)
                }
                Err(e) => {
                    eprintln!("[vision] Failed to load SCRFD: {}", e);
                    None
                }
            }
        } else {
            eprintln!("[vision] SCRFD model not found at {:?}", scrfd_path);
            None
        };

        let iris_detector = if iris_path.exists() {
            match IrisDetector::new(&iris_path) {
                Ok(d) => {
                    println!("[vision] Iris model loaded from {:?}", iris_path);
                    Some(d)
                }
                Err(e) => {
                    eprintln!("[vision] Failed to load iris model: {}", e);
                    None
                }
            }
        } else {
            eprintln!("[vision] Iris model not found at {:?}", iris_path);
            None
        };

        let face_recognizer = if arcface_path.exists() {
            match FaceRecognizer::new(&arcface_path) {
                Ok(r) => {
                    println!("[vision] ArcFace loaded from {:?}", arcface_path);
                    Some(r)
                }
                Err(e) => {
                    eprintln!("[vision] Failed to load ArcFace: {}", e);
                    None
                }
            }
        } else {
            eprintln!("[vision] ArcFace model not found at {:?}", arcface_path);
            None
        };

        Ok(Self {
            person_detector,
            face_detector,
            iris_detector,
            face_recognizer,
            models_dir: models_dir.to_path_buf(),
        })
    }

    /// Returns which models are loaded.
    pub fn status(&self) -> VisionStatus {
        VisionStatus {
            person_detection: self.person_detector.is_some(),
            face_detection: self.face_detector.is_some(),
            iris_detection: self.iris_detector.is_some(),
            face_recognition: self.face_recognizer.is_some(),
            models_dir: self.models_dir.to_string_lossy().to_string(),
        }
    }

    /// Process a single frame (base64 JPEG) and return all detection results.
    pub fn process_frame(&mut self, image_data: &str) -> Result<FrameResult> {
        let img = preprocess::decode_base64_image(image_data)
            .context("Failed to decode frame image")?;

        // 1. Person detection
        let persons = if let Some(ref mut detector) = self.person_detector {
            detector.detect(&img).unwrap_or_default()
        } else {
            Vec::new()
        };

        // 2. Face detection + gaze estimation
        let face_dets = if let Some(ref mut detector) = self.face_detector {
            detector.detect(&img).unwrap_or_default()
        } else {
            Vec::new()
        };

        let iris_results: Vec<Option<self::iris::IrisGaze>> =
            if let Some(ref mut iris_det) = self.iris_detector {
                face_dets
                    .iter()
                    .map(|f| iris_det.estimate(&img, &f.landmarks).ok())
                    .collect()
            } else {
                face_dets.iter().map(|_| None).collect()
            };

        let faces: Vec<FaceWithGaze> = face_dets
            .iter()
            .zip(iris_results.iter())
            .map(|(f, iris)| {
                let gaze = estimate_gaze(&f.landmarks, &f.bbox, iris.as_ref());
                FaceWithGaze {
                    bbox: f.bbox,
                    gaze,
                }
            })
            .collect();

        // 3. Face recognition
        let recognitions = if let Some(ref mut recognizer) = self.face_recognizer {
            recognizer.recognize(&img, &face_dets).unwrap_or_default()
        } else {
            Vec::new()
        };

        Ok(FrameResult {
            persons,
            faces,
            recognitions,
        })
    }

    /// Register a face from a base64 image.
    pub fn register_face(&mut self, image_data: &str, name: &str) -> Result<bool> {
        let img = preprocess::decode_base64_image(image_data)?;

        let face_detector = self
            .face_detector
            .as_mut()
            .context("Face detector not loaded")?;

        let faces = face_detector.detect(&img)?;

        let face_recognizer = self
            .face_recognizer
            .as_mut()
            .context("Face recognizer not loaded")?;
        let face = faces.first().context("No face detected")?;

        let embedding = face_recognizer.extract_embedding(&img, face)?;
        face_recognizer.add_registered(RegisteredFace {
            name: name.to_string(),
            embedding,
        });

        Ok(true)
    }

    /// Get registered faces for serialization.
    pub fn registered_faces(&self) -> Vec<RegisteredFace> {
        if let Some(ref r) = self.face_recognizer {
            r.registered_faces().to_vec()
        } else {
            Vec::new()
        }
    }

    /// Load registered faces from deserialized data.
    pub fn load_registered_faces(&mut self, faces: Vec<RegisteredFace>) {
        if let Some(ref mut r) = self.face_recognizer {
            r.set_registered(faces);
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct VisionStatus {
    pub person_detection: bool,
    pub face_detection: bool,
    pub iris_detection: bool,
    pub face_recognition: bool,
    pub models_dir: String,
}
