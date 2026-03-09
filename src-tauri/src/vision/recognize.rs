use anyhow::{anyhow, Context, Result};
use image::DynamicImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use super::preprocess::{estimate_similarity_transform, warp_affine};
use super::types::{FaceDetection, RecognitionResult, RegisteredFace};

const FACE_SIZE: u32 = 112;
const MATCH_THRESHOLD: f32 = 0.4;

const ARCFACE_DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

pub struct FaceRecognizer {
    session: Session,
    registered: Vec<RegisteredFace>,
}

impl FaceRecognizer {
    pub fn new(model_path: &Path) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load ArcFace model: {e}"))?;
        Ok(Self {
            session,
            registered: Vec::new(),
        })
    }

    pub fn set_registered(&mut self, faces: Vec<RegisteredFace>) {
        self.registered = faces;
    }

    pub fn registered_faces(&self) -> &[RegisteredFace] {
        &self.registered
    }

    pub fn add_registered(&mut self, face: RegisteredFace) {
        self.registered.push(face);
    }

    pub fn extract_embedding(
        &mut self,
        img: &DynamicImage,
        face: &FaceDetection,
    ) -> Result<Vec<f32>> {
        let aligned = align_face(img, &face.landmarks)?;
        self.run_inference(&aligned)
    }

    pub fn recognize(
        &mut self,
        img: &DynamicImage,
        faces: &[FaceDetection],
    ) -> Result<Vec<RecognitionResult>> {
        if self.registered.is_empty() {
            return Ok(Vec::new());
        }

        let mut results = Vec::new();
        for face in faces {
            let embedding = match self.extract_embedding(img, face) {
                Ok(e) => e,
                Err(_) => continue,
            };

            let (best_name, best_distance) = find_best_match(&self.registered, &embedding);
            results.push(RecognitionResult {
                name: best_name,
                distance: best_distance,
                bbox: face.bbox,
            });
        }
        Ok(results)
    }

    fn run_inference(&mut self, face_img: &image::RgbImage) -> Result<Vec<f32>> {
        let (w, h) = (face_img.width(), face_img.height());
        let mut data = vec![0.0f32; 3 * h as usize * w as usize];

        for y in 0..h {
            for x in 0..w {
                let pixel = face_img.get_pixel(x, y);
                let idx = (y * w + x) as usize;
                data[idx] = (pixel[0] as f32 - 127.5) / 127.5;
                data[h as usize * w as usize + idx] = (pixel[1] as f32 - 127.5) / 127.5;
                data[2 * h as usize * w as usize + idx] = (pixel[2] as f32 - 127.5) / 127.5;
            }
        }

        let input = Array4::from_shape_vec((1, 3, h as usize, w as usize), data)
            .context("Failed to create input tensor")?;
        let input_tensor = Tensor::from_array(input).map_err(|e| anyhow!("{e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow!("{e}"))?;
        let output = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow!("{e}"))?;

        let embedding: Vec<f32> = output.iter().copied().collect();
        drop(outputs);

        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-6 {
            Ok(embedding.iter().map(|x| x / norm).collect())
        } else {
            Ok(embedding)
        }
    }
}

fn align_face(img: &DynamicImage, landmarks: &[[f32; 2]; 5]) -> Result<image::RgbImage> {
    let matrix = estimate_similarity_transform(landmarks.as_slice(), &ARCFACE_DST);
    let rgb = img.to_rgb8();
    Ok(warp_affine(&rgb, &matrix, FACE_SIZE, FACE_SIZE))
}

fn find_best_match(registered: &[RegisteredFace], embedding: &[f32]) -> (String, f32) {
    let mut best_name = "不明".to_string();
    let mut best_distance = f32::MAX;

    for face in registered {
        let dist = cosine_distance(embedding, &face.embedding);
        if dist < best_distance {
            best_distance = dist;
            best_name = if dist < MATCH_THRESHOLD {
                face.name.clone()
            } else {
                "不明".to_string()
            };
        }
    }

    (best_name, best_distance)
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    1.0 - dot
}
