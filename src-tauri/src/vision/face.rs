use anyhow::{anyhow, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use super::preprocess::{image_to_chw_normalized, letterbox, nms};
use super::types::FaceDetection;

const INPUT_SIZE: u32 = 640;
const CONF_THRESHOLD: f32 = 0.5;
const IOU_THRESHOLD: f32 = 0.4;
const STRIDES: [usize; 3] = [8, 16, 32];
const NUM_ANCHORS: usize = 2;

pub struct FaceDetector {
    session: Session,
}

impl FaceDetector {
    pub fn new(model_path: &Path) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load SCRFD model: {e}"))?;
        Ok(Self { session })
    }

    pub fn detect(&mut self, img: &image::DynamicImage) -> Result<Vec<FaceDetection>> {
        let (letterboxed, scale, pad_x, pad_y) = letterbox(img, INPUT_SIZE, INPUT_SIZE);
        let input =
            image_to_chw_normalized(&letterboxed, [127.5, 127.5, 127.5], [128.0, 128.0, 128.0]);
        let input_tensor = Tensor::from_array(input).map_err(|e| anyhow!("{e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow!("{e}"))?;

        let num_outputs = outputs.len();
        let mut extracted = Vec::new();
        for i in 0..num_outputs {
            let arr = outputs[i]
                .try_extract_array::<f32>()
                .map_err(|e| anyhow!("{e}"))?;
            extracted.push(arr.to_owned());
        }
        drop(outputs);

        // SCRFD outputs are type-grouped:
        //   9 outputs: scores[0..3], bboxes[3..6], kps[6..9] (one per stride)
        //   6 outputs: scores[0..3], bboxes[3..6] (no keypoints)
        let has_kps = num_outputs >= 9;
        let num_strides = 3.min(num_outputs / 2);

        let mut all_scores = Vec::new();
        let mut all_landmarks = Vec::new();
        let mut all_xyxy = Vec::new();
        let mut all_boxes = Vec::new();

        for (stride_idx, &stride) in STRIDES.iter().enumerate().take(num_strides) {
            let feat_h = INPUT_SIZE as usize / stride;
            let feat_w = INPUT_SIZE as usize / stride;

            let scores_arr = &extracted[stride_idx];
            let bboxes_arr = &extracted[num_strides + stride_idx];
            let kps_arr = if has_kps {
                Some(&extracted[num_strides * 2 + stride_idx])
            } else {
                None
            };

            let num_proposals = scores_arr.shape()[0];
            let expected = feat_h * feat_w * NUM_ANCHORS;
            let actual_proposals = num_proposals.min(expected);

            for i in 0..actual_proposals {
                let score = scores_arr[[i, 0]];
                if score < CONF_THRESHOLD {
                    continue;
                }

                let anchor_idx = i / NUM_ANCHORS;
                let row = anchor_idx / feat_w;
                let col = anchor_idx % feat_w;
                let anchor_x = col as f32 * stride as f32;
                let anchor_y = row as f32 * stride as f32;

                let left = bboxes_arr[[i, 0]] * stride as f32;
                let top = bboxes_arr[[i, 1]] * stride as f32;
                let right = bboxes_arr[[i, 2]] * stride as f32;
                let bottom = bboxes_arr[[i, 3]] * stride as f32;

                let x1 = (anchor_x - left - pad_x) / scale;
                let y1 = (anchor_y - top - pad_y) / scale;
                let x2 = (anchor_x + right - pad_x) / scale;
                let y2 = (anchor_y + bottom - pad_y) / scale;

                let mut landmarks = [[0.0f32; 2]; 5];
                if let Some(kps) = kps_arr {
                    for k in 0..5 {
                        landmarks[k] = [
                            (anchor_x + kps[[i, k * 2]] * stride as f32 - pad_x) / scale,
                            (anchor_y + kps[[i, k * 2 + 1]] * stride as f32 - pad_y) / scale,
                        ];
                    }
                }

                all_xyxy.push([x1, y1, x2, y2]);
                all_scores.push(score);
                all_landmarks.push(landmarks);
                all_boxes.push([x1, y1, x2 - x1, y2 - y1]);
            }
        }

        let keep = nms(&all_xyxy, &all_scores, IOU_THRESHOLD);

        Ok(keep
            .into_iter()
            .map(|idx| FaceDetection {
                bbox: [
                    all_boxes[idx][0].max(0.0),
                    all_boxes[idx][1].max(0.0),
                    all_boxes[idx][2].max(0.0),
                    all_boxes[idx][3].max(0.0),
                ],
                score: all_scores[idx],
                landmarks: all_landmarks[idx],
            })
            .collect())
    }
}
