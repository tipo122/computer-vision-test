use anyhow::{anyhow, Result};
use ndarray::ArrayViewD;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use super::preprocess::{image_to_chw_01, letterbox, nms};
use super::types::PersonDetection;

const INPUT_SIZE: u32 = 640;
const CONF_THRESHOLD: f32 = 0.45;
const IOU_THRESHOLD: f32 = 0.5;
const PERSON_CLASS: usize = 0;

pub struct YoloDetector {
    session: Session,
}

impl YoloDetector {
    pub fn new(model_path: &Path) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load YOLOv8 model: {e}"))?;
        Ok(Self { session })
    }

    pub fn detect(&mut self, img: &image::DynamicImage) -> Result<Vec<PersonDetection>> {
        let (letterboxed, scale, pad_x, pad_y) = letterbox(img, INPUT_SIZE, INPUT_SIZE);
        let input = image_to_chw_01(&letterboxed);
        let input_tensor = Tensor::from_array(input).map_err(|e| anyhow!("{e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow!("{e}"))?;
        let output = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow!("{e}"))?;

        let output_owned = output.to_owned();
        drop(outputs);

        Ok(Self::postprocess(
            output_owned.view(),
            scale,
            pad_x,
            pad_y,
        ))
    }

    fn postprocess(
        output: ArrayViewD<f32>,
        scale: f32,
        pad_x: f32,
        pad_y: f32,
    ) -> Vec<PersonDetection> {
        let shape = output.shape();
        let num_classes = shape[1] - 4;
        let num_proposals = shape[2];

        let mut scores = Vec::new();
        let mut xyxy_boxes = Vec::new();

        for i in 0..num_proposals {
            let person_score = output[[0, 4 + PERSON_CLASS, i]];
            if person_score < CONF_THRESHOLD {
                continue;
            }

            let mut is_person = true;
            for c in 0..num_classes {
                if c == PERSON_CLASS {
                    continue;
                }
                if output[[0, 4 + c, i]] > person_score {
                    is_person = false;
                    break;
                }
            }
            if !is_person {
                continue;
            }

            let cx = output[[0, 0, i]];
            let cy = output[[0, 1, i]];
            let w = output[[0, 2, i]];
            let h = output[[0, 3, i]];

            let x1 = ((cx - w / 2.0) - pad_x) / scale;
            let y1 = ((cy - h / 2.0) - pad_y) / scale;
            let x2 = ((cx + w / 2.0) - pad_x) / scale;
            let y2 = ((cy + h / 2.0) - pad_y) / scale;

            xyxy_boxes.push([x1, y1, x2, y2]);
            scores.push(person_score);
        }

        let keep = nms(&xyxy_boxes, &scores, IOU_THRESHOLD);

        keep.into_iter()
            .map(|idx| {
                let [x1, y1, x2, y2] = xyxy_boxes[idx];
                PersonDetection {
                    bbox: [x1.max(0.0), y1.max(0.0), (x2 - x1).max(0.0), (y2 - y1).max(0.0)],
                    score: scores[idx],
                }
            })
            .collect()
    }
}
