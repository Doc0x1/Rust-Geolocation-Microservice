use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2, Array4};
use ort::{inputs, session::Session, value::Tensor};
use serde::Serialize;
use std::{fs, path::Path, sync::Mutex};

#[derive(Debug, Serialize, Clone)]
pub struct Prediction {
    pub lat: f32,
    pub lon: f32,
    pub confidence: f32,
}

pub struct GeoCLIPModel {
    session: Mutex<Session>,
    /// shape [N, 2] — GPS coordinates (lat, lon)
    gps_gallery: Array2<f32>,
    /// shape [N, 512] — L2-normalized CLIP embeddings for each GPS location
    gallery_embeddings: Array2<f32>,
}

// ort::Session is Send + Sync in ort v2
unsafe impl Send for GeoCLIPModel {}
unsafe impl Sync for GeoCLIPModel {}

impl GeoCLIPModel {
    pub fn load(onnx_path: &str, gallery_path: &str, embeddings_path: &str) -> Result<Self> {
        tracing::info!("Loading ONNX encoder from {onnx_path}");
        let session = Session::builder()
            .context("failed to create ort session builder")?
            .commit_from_file(onnx_path)
            .with_context(|| format!("failed to load ONNX model from {onnx_path}"))?;

        tracing::info!("Loading GPS gallery from {gallery_path}");
        let gps_gallery = load_npy_f32_2d(gallery_path)
            .with_context(|| format!("failed to load GPS gallery from {gallery_path}"))?;

        tracing::info!("Loading gallery embeddings from {embeddings_path}");
        let gallery_embeddings = load_npy_f32_2d(embeddings_path)
            .with_context(|| format!("failed to load embeddings from {embeddings_path}"))?;

        tracing::info!(
            "Model loaded. Gallery size: {} locations",
            gps_gallery.nrows()
        );

        Ok(Self {
            session: Mutex::new(session),
            gps_gallery,
            gallery_embeddings,
        })
    }

    /// Run inference on a preprocessed image tensor `[1, 3, 224, 224]`.
    /// Returns top-k predictions sorted by confidence descending.
    pub fn predict(&self, image: Array4<f32>, top_k: usize) -> Result<Vec<Prediction>> {
        // Create ort Tensor from ndarray array, then run inference
        let tensor = Tensor::from_array(image).context("failed to create input tensor")?;
        let mut session_guard = self.session.lock().expect("session mutex poisoned");
        let outputs = session_guard
            .run(inputs![tensor])
            .context("ort inference failed")?;

        // Extract embedding — shape [1, D]
        let embedding_raw = outputs[0]
            .try_extract_array::<f32>()
            .context("failed to extract encoder output")?;

        let d = embedding_raw.len();
        let flat: Vec<f32> = embedding_raw.iter().copied().collect();
        let embedding = Array1::from_vec(flat);
        let embedding = embedding.into_shape_with_order(d).context("reshape failed")?;

        // L2-normalize
        let norm = embedding.dot(&embedding).sqrt();
        let embedding: Array1<f32> = if norm > 1e-8 {
            embedding.mapv(|v| v / norm)
        } else {
            embedding.to_owned()
        };

        // Cosine similarity: gallery_embeddings [N, D] × embedding [D] → [N]
        let similarities: Array1<f32> = self.gallery_embeddings.dot(&embedding);

        // Find top-k indices by descending similarity
        let n = similarities.len();
        let k = top_k.min(n);
        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_unstable_by(|&a, &b| {
            similarities[b]
                .partial_cmp(&similarities[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top_indices = &indices[..k];

        // Softmax over top-k raw scores → calibrated confidence
        let top_scores: Vec<f32> = top_indices.iter().map(|&i| similarities[i]).collect();
        let confidences = softmax(&top_scores);

        let predictions = top_indices
            .iter()
            .zip(confidences)
            .map(|(&i, confidence)| Prediction {
                lat: self.gps_gallery[[i, 0]],
                lon: self.gps_gallery[[i, 1]],
                confidence,
            })
            .collect();

        Ok(predictions)
    }
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

/// Minimal .npy v1.0 loader for row-major float32 2D arrays.
///
/// Format reference: https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html
fn load_npy_f32_2d(path: &str) -> Result<Array2<f32>> {
    let bytes = fs::read(Path::new(path))
        .with_context(|| format!("cannot read {path}"))?;

    // Magic: \x93NUMPY
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("{path}: not a valid .npy file");
    }

    let major = bytes[6];
    let minor = bytes[7];
    if major != 1 {
        bail!("{path}: unsupported npy version {major}.{minor}");
    }

    // Header length: 2 bytes LE (version 1.x)
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header_start = 10;
    let header_end = header_start + header_len;

    if bytes.len() < header_end {
        bail!("{path}: file truncated in header");
    }

    let header = std::str::from_utf8(&bytes[header_start..header_end])
        .context("npy header is not UTF-8")?;

    // Parse shape from header string like: {'descr': '<f4', 'fortran_order': False, 'shape': (N, D), }
    if header.contains("'fortran_order': True") || header.contains("\"fortran_order\": true") {
        bail!("{path}: Fortran-order arrays not supported");
    }

    let shape = parse_npy_shape(header)
        .with_context(|| format!("{path}: failed to parse shape from header: {header}"))?;

    if shape.len() != 2 {
        bail!("{path}: expected 2D array, got {}D", shape.len());
    }

    let (rows, cols) = (shape[0], shape[1]);
    let data_start = header_end;
    let expected_bytes = rows * cols * 4;

    if bytes.len() < data_start + expected_bytes {
        bail!("{path}: file truncated in data (expected {expected_bytes} bytes)");
    }

    let data_slice = &bytes[data_start..data_start + expected_bytes];
    let floats: Vec<f32> = data_slice
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    Array2::from_shape_vec((rows, cols), floats)
        .context("failed to construct Array2 from npy data")
}

/// Extracts shape tuple from a numpy header string.
/// Handles `'shape': (N, D),` and `'shape': (N,),` formats.
fn parse_npy_shape(header: &str) -> Option<Vec<usize>> {
    let key = "'shape':";
    let start = header.find(key)? + key.len();
    let rest = header[start..].trim_start();
    let lparen = rest.find('(')?;
    let rparen = rest.find(')')?;
    let inner = &rest[lparen + 1..rparen];

    let dims: Vec<usize> = inner
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();

    if dims.is_empty() {
        None
    } else {
        Some(dims)
    }
}
