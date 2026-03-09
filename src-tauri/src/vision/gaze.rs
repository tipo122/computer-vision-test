use super::types::{GazeDebug, GazeResult};

/// Estimate gaze direction from 5 facial keypoints using simplified head pose estimation.
///
/// Instead of full PnP solving, we use geometric ratios of the keypoints
/// to estimate yaw, pitch, and roll, which is faster and dependency-free.
pub fn estimate_gaze(landmarks: &[[f32; 2]; 5], _bbox: &[f32; 4]) -> GazeResult {
    let left_eye = landmarks[0];
    let right_eye = landmarks[1];
    let nose = landmarks[2];
    let left_mouth = landmarks[3];
    let right_mouth = landmarks[4];

    // --- Yaw estimation ---
    // Ratio of nose-to-left-eye vs nose-to-right-eye horizontal distance
    let eye_center_x = (left_eye[0] + right_eye[0]) / 2.0;
    let eye_width = (right_eye[0] - left_eye[0]).abs();
    let yaw = if eye_width > 1.0 {
        (nose[0] - eye_center_x) / eye_width
    } else {
        0.0
    };

    // --- Pitch estimation ---
    // Vertical position of nose relative to eye-mouth midline
    let eye_center_y = (left_eye[1] + right_eye[1]) / 2.0;
    let mouth_center_y = (left_mouth[1] + right_mouth[1]) / 2.0;
    let face_height = (mouth_center_y - eye_center_y).abs();
    let face_center_y = (eye_center_y + mouth_center_y) / 2.0;
    let pitch = if face_height > 1.0 {
        (nose[1] - face_center_y) / face_height
    } else {
        0.0
    };

    // --- Roll estimation ---
    // Angle of the eye line relative to horizontal
    let dy = right_eye[1] - left_eye[1];
    let dx = right_eye[0] - left_eye[0];
    let roll = dy.atan2(dx); // radians

    // --- 3D depth cue from face asymmetry ---
    // Use the 3D model points to improve yaw estimation
    let nose_to_left = ((nose[0] - left_eye[0]).powi(2) + (nose[1] - left_eye[1]).powi(2)).sqrt();
    let nose_to_right =
        ((nose[0] - right_eye[0]).powi(2) + (nose[1] - right_eye[1]).powi(2)).sqrt();
    let asymmetry = if (nose_to_left + nose_to_right) > 1.0 {
        (nose_to_right - nose_to_left) / (nose_to_left + nose_to_right)
    } else {
        0.0
    };

    // Combined yaw uses both center-offset and asymmetry
    let refined_yaw = yaw * 0.5 + asymmetry * 0.5;

    // --- Scoring ---
    let yaw_abs = refined_yaw.abs();
    let pitch_abs = pitch.abs();
    let roll_abs = roll.abs();

    // Head is roughly facing camera if yaw and pitch are small
    let yaw_score = 1.0 - (yaw_abs / 0.25).min(1.0);
    let pitch_score = 1.0 - (pitch_abs / 0.25).min(1.0);
    let roll_score = 1.0 - (roll_abs / 0.5).min(1.0); // roll is less important

    let confidence = (yaw_score * 0.45 + pitch_score * 0.45 + roll_score * 0.1).clamp(0.0, 1.0);
    let is_looking = confidence > 0.55;

    GazeResult {
        is_looking_at_camera: is_looking,
        confidence,
        debug: GazeDebug {
            head_yaw: refined_yaw,
            head_pitch: pitch,
            head_roll: roll,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frontal_face() {
        // Symmetrical frontal face
        let landmarks = [
            [100.0, 80.0],  // left eye
            [160.0, 80.0],  // right eye
            [130.0, 120.0], // nose
            [110.0, 160.0], // left mouth
            [150.0, 160.0], // right mouth
        ];
        let bbox = [80.0, 60.0, 100.0, 120.0];
        let result = estimate_gaze(&landmarks, &bbox);
        assert!(result.is_looking_at_camera);
        assert!(result.confidence > 0.7);
    }

    #[test]
    fn test_turned_face() {
        // Face turned strongly to the right
        let landmarks = [
            [140.0, 80.0],  // left eye (shifted right)
            [180.0, 80.0],  // right eye
            [175.0, 120.0], // nose (far right)
            [150.0, 160.0], // left mouth
            [185.0, 160.0], // right mouth
        ];
        let bbox = [120.0, 60.0, 80.0, 120.0];
        let result = estimate_gaze(&landmarks, &bbox);
        assert!(!result.is_looking_at_camera);
    }
}
