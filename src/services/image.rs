use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{imageops::FilterType, DynamicImage, ImageReader};
use ndarray::Array4;
use std::io::Cursor;

/// CLIP ViT-L/14 normalization constants
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

const ALLOWED_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp"];

/// Validate that a filename has an allowed image extension.
pub fn is_allowed_filename(filename: &str) -> bool {
    filename
        .rsplit('.')
        .next()
        .map(|ext| ALLOWED_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
        .unwrap_or(false)
}

/// Decode a base64 data URI and preprocess for CLIP.
/// Expected format: `data:image/<type>;base64,<data>`
pub fn decode_base64_image(data_uri: &str) -> Result<Array4<f32>> {
    let comma_pos = data_uri
        .find(',')
        .context("base64 image missing comma separator")?;
    let header = &data_uri[..comma_pos];

    if !header.starts_with("data:image/") {
        bail!("invalid image data URI header");
    }

    let encoded = &data_uri[comma_pos + 1..];
    let bytes = STANDARD.decode(encoded).context("base64 decode failed")?;
    let img = load_image_from_bytes(&bytes)?;
    Ok(preprocess_for_clip(img))
}

/// Load raw image bytes (multipart upload) and preprocess for CLIP.
pub fn decode_upload_bytes(bytes: &[u8]) -> Result<Array4<f32>> {
    let img = load_image_from_bytes(bytes)?;
    Ok(preprocess_for_clip(img))
}

fn load_image_from_bytes(bytes: &[u8]) -> Result<DynamicImage> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to guess image format")?;
    reader.decode().context("failed to decode image")
}

/// Resize to 224×224, convert to RGB f32, apply CLIP mean/std normalization.
/// Returns shape [1, 3, 224, 224] (NCHW).
fn preprocess_for_clip(img: DynamicImage) -> Array4<f32> {
    let resized = img.resize_exact(224, 224, FilterType::CatmullRom);
    let rgb = resized.to_rgb8();
    let raw = rgb.into_raw(); // [H*W*3] u8, HWC layout

    let mut tensor = Array4::<f32>::zeros((1, 3, 224, 224));

    for h in 0..224usize {
        for w in 0..224usize {
            let pixel_offset = (h * 224 + w) * 3;
            for c in 0..3usize {
                let pixel_val = raw[pixel_offset + c] as f32 / 255.0;
                let normalized = (pixel_val - CLIP_MEAN[c]) / CLIP_STD[c];
                tensor[[0, c, h, w]] = normalized;
            }
        }
    }

    tensor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowed_extensions_pass() {
        assert!(is_allowed_filename("photo.jpg"));
        assert!(is_allowed_filename("image.PNG"));
        assert!(is_allowed_filename("pic.webp"));
        assert!(is_allowed_filename("snap.jpeg"));
    }

    #[test]
    fn disallowed_extensions_fail() {
        assert!(!is_allowed_filename("file.gif"));
        assert!(!is_allowed_filename("file.bmp"));
        assert!(!is_allowed_filename("file"));
    }

    #[test]
    fn bad_base64_uri_fails() {
        assert!(decode_base64_image("not_a_uri").is_err());
        assert!(decode_base64_image("text/plain;base64,abc").is_err());
    }
}
