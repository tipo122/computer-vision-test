use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView, Rgb, RgbImage};
use ndarray::Array4;

/// Decode a base64 data URL (e.g. "data:image/jpeg;base64,...") into a DynamicImage.
pub fn decode_base64_image(data: &str) -> Result<DynamicImage> {
    let b64_data = if let Some(pos) = data.find(",") {
        &data[pos + 1..]
    } else {
        data
    };
    let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64_data)
        .context("base64 decode failed")?;
    let img = image::load_from_memory(&bytes).context("image decode failed")?;
    Ok(img)
}

/// Resize with letterbox padding (preserves aspect ratio).
/// Returns (resized_image, scale, pad_x, pad_y).
pub fn letterbox(
    img: &DynamicImage,
    target_w: u32,
    target_h: u32,
) -> (RgbImage, f32, f32, f32) {
    let (iw, ih) = img.dimensions();
    let scale = (target_w as f32 / iw as f32).min(target_h as f32 / ih as f32);
    let new_w = (iw as f32 * scale) as u32;
    let new_h = (ih as f32 * scale) as u32;

    let resized = img.resize_exact(new_w, new_h, image::imageops::FilterType::Lanczos3);
    let rgb = resized.to_rgb8();

    let pad_x = (target_w - new_w) as f32 / 2.0;
    let pad_y = (target_h - new_h) as f32 / 2.0;

    let mut canvas = RgbImage::from_pixel(target_w, target_h, Rgb([114, 114, 114]));
    image::imageops::overlay(&mut canvas, &rgb, pad_x as i64, pad_y as i64);

    (canvas, scale, pad_x, pad_y)
}

/// Convert RGB image to CHW float32 tensor, normalized to [0, 1].
pub fn image_to_chw_01(img: &RgbImage) -> Array4<f32> {
    let (w, h) = img.dimensions();
    let mut data = vec![0.0f32; 3 * h as usize * w as usize];
    for y in 0..h {
        for x in 0..w {
            let pixel = img.get_pixel(x, y);
            let idx = (y * w + x) as usize;
            data[idx] = pixel[0] as f32 / 255.0;
            data[h as usize * w as usize + idx] = pixel[1] as f32 / 255.0;
            data[2 * h as usize * w as usize + idx] = pixel[2] as f32 / 255.0;
        }
    }
    Array4::from_shape_vec((1, 3, h as usize, w as usize), data).unwrap()
}

/// Convert RGB image to CHW float32 tensor with mean/std normalization.
/// result = (pixel - mean) / std
pub fn image_to_chw_normalized(img: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> Array4<f32> {
    let (w, h) = img.dimensions();
    let mut data = vec![0.0f32; 3 * h as usize * w as usize];
    for y in 0..h {
        for x in 0..w {
            let pixel = img.get_pixel(x, y);
            let idx = (y * w + x) as usize;
            data[idx] = (pixel[0] as f32 - mean[0]) / std[0];
            data[h as usize * w as usize + idx] = (pixel[1] as f32 - mean[1]) / std[1];
            data[2 * h as usize * w as usize + idx] = (pixel[2] as f32 - mean[2]) / std[2];
        }
    }
    Array4::from_shape_vec((1, 3, h as usize, w as usize), data).unwrap()
}

/// Compute IoU (Intersection over Union) between two boxes [x1, y1, x2, y2].
pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let inter_x1 = a[0].max(b[0]);
    let inter_y1 = a[1].max(b[1]);
    let inter_x2 = a[2].min(b[2]);
    let inter_y2 = a[3].min(b[3]);

    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter_area = inter_w * inter_h;

    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union_area = area_a + area_b - inter_area;

    if union_area > 0.0 {
        inter_area / union_area
    } else {
        0.0
    }
}

/// Non-Maximum Suppression. Takes boxes as [x1, y1, x2, y2] and scores.
/// Returns indices of kept boxes.
pub fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..scores.len()).collect();
    indices.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());

    let mut keep = Vec::new();
    let mut suppressed = vec![false; indices.len()];

    for i in 0..indices.len() {
        if suppressed[i] {
            continue;
        }
        let idx = indices[i];
        keep.push(idx);
        for j in (i + 1)..indices.len() {
            if suppressed[j] {
                continue;
            }
            if iou(&boxes[idx], &boxes[indices[j]]) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    keep
}

/// Compute 2D similarity transform matrix from source to destination points.
/// Returns [[a, -b, tx], [b, a, ty]] affine matrix.
pub fn estimate_similarity_transform(
    src: &[[f32; 2]],
    dst: &[[f32; 2]],
) -> [[f32; 3]; 2] {
    let n = src.len();
    assert!(n >= 2);

    // Solve for [a, b, tx, ty] using least squares:
    // dst_x = a * src_x - b * src_y + tx
    // dst_y = b * src_x + a * src_y + ty
    let mut ata = [[0.0f32; 4]; 4];
    let mut atb = [0.0f32; 4];

    for i in 0..n {
        let sx = src[i][0];
        let sy = src[i][1];
        let dx = dst[i][0];
        let dy = dst[i][1];

        // Row 1: [sx, -sy, 1, 0] * [a, b, tx, ty]' = dx
        let r1 = [sx, -sy, 1.0, 0.0];
        // Row 2: [sy, sx, 0, 1] * [a, b, tx, ty]' = dy
        let r2 = [sy, sx, 0.0, 1.0];

        for j in 0..4 {
            for k in 0..4 {
                ata[j][k] += r1[j] * r1[k] + r2[j] * r2[k];
            }
            atb[j] += r1[j] * dx + r2[j] * dy;
        }
    }

    // Solve 4x4 system using Gaussian elimination
    let params = solve_4x4(ata, atb);
    let (a, b, tx, ty) = (params[0], params[1], params[2], params[3]);

    [[a, -b, tx], [b, a, ty]]
}

fn solve_4x4(mut a: [[f32; 4]; 4], mut b: [f32; 4]) -> [f32; 4] {
    // Gaussian elimination with partial pivoting
    for col in 0..4 {
        let mut max_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..4 {
            if a[row][col].abs() > max_val {
                max_val = a[row][col].abs();
                max_row = row;
            }
        }
        a.swap(col, max_row);
        b.swap(col, max_row);

        let pivot = a[col][col];
        if pivot.abs() < 1e-10 {
            continue;
        }
        for row in (col + 1)..4 {
            let factor = a[row][col] / pivot;
            for k in col..4 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    // Back substitution
    let mut x = [0.0f32; 4];
    for i in (0..4).rev() {
        x[i] = b[i];
        for j in (i + 1)..4 {
            x[i] -= a[i][j] * x[j];
        }
        if a[i][i].abs() > 1e-10 {
            x[i] /= a[i][i];
        }
    }
    x
}

/// Warp an image using a 2x3 affine matrix with bilinear interpolation.
pub fn warp_affine(
    src: &RgbImage,
    matrix: &[[f32; 3]; 2],
    out_w: u32,
    out_h: u32,
) -> RgbImage {
    let (sw, sh) = src.dimensions();
    let mut dst = RgbImage::new(out_w, out_h);

    // Invert the 2x3 affine matrix
    let a = matrix[0][0];
    let b = -matrix[0][1]; // matrix stores [a, -b, tx] so b = -matrix[0][1]
    let tx = matrix[0][2];
    let ty = matrix[1][2];

    let det = a * a + b * b;
    if det.abs() < 1e-10 {
        return dst;
    }

    let inv_a = a / det;
    let inv_b = b / det;
    let _inv_tx = -(inv_a * tx + inv_b * ty);
    let _inv_ty = -(-inv_b * tx + inv_a * ty);

    for y in 0..out_h {
        for x in 0..out_w {
            let fx = x as f32;
            let fy = y as f32;
            let sx = inv_a * (fx - tx) + inv_b * (fy - ty);
            let sy = -inv_b * (fx - tx) + inv_a * (fy - ty);

            if sx < 0.0 || sy < 0.0 || sx >= (sw - 1) as f32 || sy >= (sh - 1) as f32 {
                continue;
            }

            // Bilinear interpolation
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = src.get_pixel(x0, y0);
            let p10 = src.get_pixel(x1, y0);
            let p01 = src.get_pixel(x0, y1);
            let p11 = src.get_pixel(x1, y1);

            let mut pixel = [0u8; 3];
            for c in 0..3 {
                let v = p00[c] as f32 * (1.0 - fx) * (1.0 - fy)
                    + p10[c] as f32 * fx * (1.0 - fy)
                    + p01[c] as f32 * (1.0 - fx) * fy
                    + p11[c] as f32 * fx * fy;
                pixel[c] = v.clamp(0.0, 255.0) as u8;
            }
            dst.put_pixel(x, y, Rgb(pixel));
        }
    }
    dst
}
