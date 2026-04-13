use anyhow::{Context, Result};

pub struct Config {
    pub api_key: String,
    pub csrf_secret: String,
    pub allowed_origin: String,
    pub port: u16,
    pub model_path: String,
    pub gallery_path: String,
    pub embeddings_path: String,
    #[allow(dead_code)]
    pub is_dev: bool,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("API_KEY").context("API_KEY must be set")?;
        let csrf_secret = std::env::var("CSRF_SECRET").context("CSRF_SECRET must be set")?;

        let is_dev = std::env::var("RUST_ENV").unwrap_or_else(|_| "development".into())
            != "production";

        let allowed_origin = std::env::var("NEXTJS_DOMAIN").unwrap_or_else(|_| {
            if is_dev {
                "http://localhost:3000".into()
            } else {
                "https://hacknexus.io".into()
            }
        });

        let port = std::env::var("PORT")
            .unwrap_or_else(|_| "3000".into())
            .parse::<u16>()
            .context("PORT must be a valid port number")?;

        Ok(Self {
            api_key,
            csrf_secret,
            allowed_origin,
            port,
            model_path: std::env::var("MODEL_PATH")
                .unwrap_or_else(|_| "models/clip_encoder.onnx".into()),
            gallery_path: std::env::var("GALLERY_PATH")
                .unwrap_or_else(|_| "models/gps_gallery.npy".into()),
            embeddings_path: std::env::var("EMBEDDINGS_PATH")
                .unwrap_or_else(|_| "models/gps_embeddings.npy".into()),
            is_dev,
        })
    }
}
