use super::iris::IrisGaze;
use super::types::{GazeDebug, GazeResult};

// Iris displacement (in iris-radius units) at which the score reaches zero.
// After switching to radius-normalised offsets (~5 px radius in 64 px crop):
//   0.0 = centre, 1.0 = offset by one iris width, 2.0 = clearly looking away.
const IRIS_FALLOFF_X: f32 = 1.0;
const IRIS_FALLOFF_Y: f32 = 0.8;

/// Estimate gaze direction from 5 facial keypoints and optional iris offsets.
///
/// When iris data is available it drives the result (70%); head pose acts as
/// a sanity-check / tiebreaker (30%).  Without iris data the function falls
/// back to pure head-pose estimation.
pub fn estimate_gaze(
    landmarks: &[[f32; 2]; 5],
    _bbox: &[f32; 4],
    iris: Option<&IrisGaze>,
) -> GazeResult {
    let left_eye = landmarks[0];
    let right_eye = landmarks[1];
    let nose = landmarks[2];
    let left_mouth = landmarks[3];
    let right_mouth = landmarks[4];

    // --- Head-pose estimation (supplementary) ---
    let eye_center_x = (left_eye[0] + right_eye[0]) / 2.0;
    let eye_width = (right_eye[0] - left_eye[0]).abs();
    let yaw = if eye_width > 1.0 {
        (nose[0] - eye_center_x) / eye_width
    } else {
        0.0
    };

    let eye_center_y = (left_eye[1] + right_eye[1]) / 2.0;
    let mouth_center_y = (left_mouth[1] + right_mouth[1]) / 2.0;
    let face_height = (mouth_center_y - eye_center_y).abs();
    let face_center_y = (eye_center_y + mouth_center_y) / 2.0;
    let pitch = if face_height > 1.0 {
        (nose[1] - face_center_y) / face_height
    } else {
        0.0
    };

    let dy = right_eye[1] - left_eye[1];
    let dx = right_eye[0] - left_eye[0];
    let roll = dy.atan2(dx);

    let nose_to_left =
        ((nose[0] - left_eye[0]).powi(2) + (nose[1] - left_eye[1]).powi(2)).sqrt();
    let nose_to_right =
        ((nose[0] - right_eye[0]).powi(2) + (nose[1] - right_eye[1]).powi(2)).sqrt();
    // Positive when face turns right (left eye is farther from nose than right eye).
    // This matches the sign convention of raw yaw, so the two terms reinforce each other.
    let asymmetry = if (nose_to_left + nose_to_right) > 1.0 {
        (nose_to_left - nose_to_right) / (nose_to_left + nose_to_right)
    } else {
        0.0
    };

    let refined_yaw = yaw * 0.5 + asymmetry * 0.5;

    let yaw_score = 1.0 - (refined_yaw.abs() / 0.25).min(1.0);
    let pitch_score = 1.0 - (pitch.abs() / 0.25).min(1.0);
    let roll_score = 1.0 - (roll.abs() / 0.5).min(1.0);
    let head_score =
        (yaw_score * 0.45 + pitch_score * 0.45 + roll_score * 0.1).clamp(0.0, 1.0);

    // --- Iris-based score (primary when available) ---
    let (confidence, iris_offset_x, iris_offset_y, iris_available) = if let Some(ir) = iris {
        let iris_x_score = 1.0 - (ir.offset_x.abs() / IRIS_FALLOFF_X).min(1.0);
        let iris_y_score = 1.0 - (ir.offset_y.abs() / IRIS_FALLOFF_Y).min(1.0);
        let iris_score = (iris_x_score * 0.6 + iris_y_score * 0.4).clamp(0.0, 1.0);

        // Iris drives the result (90 %); head pose acts only as a sanity gate (10 %).
        let conf = (iris_score * 0.9 + head_score * 0.1).clamp(0.0, 1.0);
        (conf, ir.offset_x, ir.offset_y, true)
    } else {
        (head_score, 0.0, 0.0, false)
    };

    GazeResult {
        is_looking_at_camera: confidence > 0.55,
        confidence,
        debug: GazeDebug {
            head_yaw: refined_yaw,
            head_pitch: pitch,
            head_roll: roll,
            iris_offset_x,
            iris_offset_y,
            iris_available,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frontal_face_no_iris() {
        let landmarks = [
            [100.0, 80.0],
            [160.0, 80.0],
            [130.0, 120.0],
            [110.0, 160.0],
            [150.0, 160.0],
        ];
        let bbox = [80.0, 60.0, 100.0, 120.0];
        let result = estimate_gaze(&landmarks, &bbox, None);
        assert!(result.is_looking_at_camera);
        assert!(result.confidence > 0.7);
    }

    #[test]
    fn test_turned_face_no_iris() {
        let landmarks = [
            [140.0, 80.0],
            [180.0, 80.0],
            [175.0, 120.0],
            [150.0, 160.0],
            [185.0, 160.0],
        ];
        let bbox = [120.0, 60.0, 80.0, 120.0];
        let result = estimate_gaze(&landmarks, &bbox, None);
        assert!(!result.is_looking_at_camera);
    }

    #[test]
    fn test_frontal_face_with_centered_iris() {
        let landmarks = [
            [100.0, 80.0],
            [160.0, 80.0],
            [130.0, 120.0],
            [110.0, 160.0],
            [150.0, 160.0],
        ];
        let bbox = [80.0, 60.0, 100.0, 120.0];
        let iris = IrisGaze {
            offset_x: 0.02,
            offset_y: 0.01,
        };
        let result = estimate_gaze(&landmarks, &bbox, Some(&iris));
        assert!(result.is_looking_at_camera);
        assert!(result.confidence > 0.8);
    }

    #[test]
    fn test_frontal_face_with_averted_iris() {
        let landmarks = [
            [100.0, 80.0],
            [160.0, 80.0],
            [130.0, 120.0],
            [110.0, 160.0],
            [150.0, 160.0],
        ];
        let bbox = [80.0, 60.0, 100.0, 120.0];
        // 1.5 iris radii off-centre = clearly looking away
        let iris = IrisGaze {
            offset_x: 1.5,
            offset_y: 0.0,
        };
        let result = estimate_gaze(&landmarks, &bbox, Some(&iris));
        assert!(!result.is_looking_at_camera);
    }
}
