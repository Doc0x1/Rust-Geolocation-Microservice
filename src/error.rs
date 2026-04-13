use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("Unauthorized")]
    Unauthorized,

    #[error("CSRF token invalid or expired")]
    CsrfInvalid,

    #[error("Invalid file type")]
    InvalidFileType,

    #[error("No image provided")]
    NoImage,

    #[error("Invalid image data")]
    InvalidImageData,

    #[error("File too large. Maximum upload size is 5MB.")]
    #[allow(dead_code)]
    PayloadTooLarge,

    #[error("Rate limit exceeded")]
    RateLimited,

    #[error("Internal server error")]
    Internal(#[from] anyhow::Error),
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let status = match &self {
            AppError::Unauthorized => StatusCode::UNAUTHORIZED,
            AppError::CsrfInvalid => StatusCode::FORBIDDEN,
            AppError::InvalidFileType | AppError::NoImage | AppError::InvalidImageData => {
                StatusCode::BAD_REQUEST
            }
            AppError::PayloadTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            AppError::RateLimited => StatusCode::TOO_MANY_REQUESTS,
            AppError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };

        let body = Json(json!({ "error": self.to_string() }));
        (status, body).into_response()
    }
}
