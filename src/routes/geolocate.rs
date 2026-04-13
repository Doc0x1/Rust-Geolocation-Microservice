use axum::{
    body::Bytes,
    extract::{ConnectInfo, Multipart, State},
    response::IntoResponse,
    Json,
};
use ndarray::Array4;
use serde::Serialize;
use serde_json::json;
use std::net::{IpAddr, SocketAddr};

use crate::{
    error::AppError,
    middleware::csrf::validate_csrf_token,
    services::image as img_service,
    state::AppState,
};

#[derive(Serialize)]
struct LocationResult {
    location: String,
    confidence: f32,
}

#[derive(Serialize)]
struct Coordinate {
    lat: f32,
    lon: f32,
}

pub async fn geolocate_image(
    State(state): State<AppState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: axum::http::HeaderMap,
    multipart: Multipart,
) -> Result<impl IntoResponse, AppError> {
    let ip: IpAddr = addr.ip();

    // Rate limit
    state.rate_limiter.check_key(&ip).map_err(|_| {
        tracing::warn!("Rate limit exceeded for {ip}");
        AppError::RateLimited
    })?;

    // CSRF validation
    let csrf_token = headers
        .get("X-CSRF-Token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    if !validate_csrf_token(csrf_token, &state.config.csrf_secret) {
        tracing::warn!("CSRF validation failed for {ip}");
        return Err(AppError::CsrfInvalid);
    }

    // Parse image from multipart fields
    let image_tensor = parse_multipart(multipart).await?;

    // Run inference (blocking — spawn onto thread pool)
    let model = state.model.clone();
    let predictions = tokio::task::spawn_blocking(move || model.predict(image_tensor, 3))
        .await
        .map_err(|e| AppError::Internal(anyhow::anyhow!("task join error: {e}")))?
        .map_err(AppError::Internal)?;

    // Reverse-geocode each prediction
    let mut location_results = Vec::with_capacity(predictions.len());
    let mut coordinates = Vec::with_capacity(predictions.len());

    for pred in &predictions {
        let location = state.geocoder.search(pred.lat, pred.lon);
        location_results.push(LocationResult {
            location,
            confidence: pred.confidence,
        });
        coordinates.push(Coordinate {
            lat: pred.lat,
            lon: pred.lon,
        });
    }

    tracing::info!("Geolocate success for {ip}");
    Ok(Json(json!({
        "data": {
            "predictions": location_results,
            "coordinates": coordinates,
        }
    })))
}

async fn parse_multipart(mut multipart: Multipart) -> Result<Array4<f32>, AppError> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|_| AppError::InvalidImageData)?
    {
        let name = field.name().unwrap_or("").to_string();

        match name.as_str() {
            "image" => {
                let filename = field.file_name().unwrap_or("").to_string();
                if !filename.is_empty() && !img_service::is_allowed_filename(&filename) {
                    return Err(AppError::InvalidFileType);
                }

                let bytes: Bytes =
                    field.bytes().await.map_err(|_| AppError::InvalidImageData)?;

                return img_service::decode_upload_bytes(&bytes)
                    .map_err(|_| AppError::InvalidImageData);
            }
            "image_data" => {
                let text = field.text().await.map_err(|_| AppError::InvalidImageData)?;

                if !text.starts_with("data:image/") {
                    return Err(AppError::InvalidImageData);
                }

                return img_service::decode_base64_image(&text)
                    .map_err(|_| AppError::InvalidImageData);
            }
            _ => continue,
        }
    }

    Err(AppError::NoImage)
}
