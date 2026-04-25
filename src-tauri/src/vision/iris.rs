use anyhow::{anyhow, Result};
use image::{DynamicImage, GenericImageView};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use super::preprocess::image_to_chw_01;

pub struct IrisDetector {
    session: Session,
}

/// Normalized iris gaze offset for one frame, averaged across both eyes.
/// Values are in [-1, 1]; near zero means looking at the camera.
pub struct IrisGaze {
    /// Positive = iris shifted right in the eye (person looking to their left).
    pub offset_x: f32,
    /// Positive = iris shifted downward in the eye.
    pub offset_y: f32,
}

impl IrisDetector {
    pub fn new(path: &Path) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow!("Failed to load iris model: {e}"))?;
        Ok(Self { session })
    }

    /// Estimate gaze direction from iris positions in both eyes.
    /// `landmarks` are the 5 SCRFD keypoints; [0]=left_eye, [1]=right_eye.
    pub fn estimate(&mut self, img: &DynamicImage, landmarks: &[[f32; 2]; 5]) -> Result<IrisGaze> {
        let left_eye = landmarks[0];
        let right_eye = landmarks[1];

        let dx = right_eye[0] - left_eye[0];
        let dy = right_eye[1] - left_eye[1];
        let inter_eye = (dx * dx + dy * dy).sqrt();
        // Crop half-size ≈ one eye width (≈35% of inter-eye distance).
        let half = (inter_eye * 0.35).max(10.0);

        let left = self.detect_iris(img, left_eye, half, false)?;
        let right = self.detect_iris(img, right_eye, half, true)?;

        Ok(IrisGaze {
            offset_x: (left[0] + right[0]) / 2.0,
            offset_y: (left[1] + right[1]) / 2.0,
        })
    }

    /// Crop one eye region, run the iris model, return [offset_x, offset_y] in [-1, 1].
    /// `flip=true` for the right eye (model expects left-eye orientation).
    fn detect_iris(
        &mut self,
        img: &DynamicImage,
        center: [f32; 2],
        half: f32,
        flip: bool,
    ) -> Result<[f32; 2]> {
        let (iw, ih) = img.dimensions();

        let x1 = (center[0] - half).max(0.0) as u32;
        let y1 = (center[1] - half).max(0.0) as u32;
        let x2 = ((center[0] + half) as u32).min(iw);
        let y2 = ((center[1] + half) as u32).min(ih);

        if x2 <= x1 || y2 <= y1 {
            return Ok([0.0, 0.0]);
        }

        let crop = img.crop_imm(x1, y1, x2 - x1, y2 - y1).to_rgb8();
        let mut resized =
            image::imageops::resize(&crop, 64, 64, image::imageops::FilterType::Lanczos3);

        if flip {
            resized = image::imageops::flip_horizontal(&resized);
        }

        let input = image_to_chw_01(&resized);
        let tensor = Tensor::from_array(input).map_err(|e| anyhow!("{e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow!("{e}"))?;

        // Output index 1 is "output_iris" [1, 15]: 5 landmarks × (x, y, z).
        // Landmark 0 = iris center; landmarks 1–4 = iris boundary in [0, 64] pixel space.
        let iris_arr = outputs[1]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow!("{e}"))?;

        let ix = iris_arr[[0, 0]];
        let iy = iris_arr[[0, 1]];

        // Iris radius = average distance from center to the 4 boundary points.
        // This self-calibrates for different eye sizes and crop resolutions.
        let radius = (1..5)
            .map(|i| {
                let bx = iris_arr[[0, i * 3]] - ix;
                let by = iris_arr[[0, i * 3 + 1]] - iy;
                (bx * bx + by * by).sqrt()
            })
            .sum::<f32>()
            / 4.0;
        drop(outputs);

        // Displacement from crop center in iris-radius units.
        // A value of 1.0 means the iris has moved one full iris-width from center.
        let (mut offset_x, offset_y) = if radius > 1.0 {
            ((ix - 32.0) / radius, (iy - 32.0) / radius)
        } else {
            // Model gave degenerate output; treat as centered.
            (0.0, 0.0)
        };

        eprintln!(
            "[iris] {} ix={:.1} iy={:.1} r={:.1} → ox={:.2} oy={:.2}",
            if flip { "R" } else { "L" },
            ix,
            iy,
            radius,
            offset_x,
            (iy - 32.0) / radius.max(1.0)
        );

        // Un-flip the horizontal offset for the right eye.
        if flip {
            offset_x = -offset_x;
        }

        Ok([offset_x, offset_y])
    }
}
