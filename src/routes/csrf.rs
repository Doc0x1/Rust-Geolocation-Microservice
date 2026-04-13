use axum::{extract::State, response::IntoResponse, Json};
use serde_json::json;
use std::net::IpAddr;

use crate::{error::AppError, middleware::csrf::generate_csrf_token, state::AppState};

pub async fn get_csrf_token(
    State(state): State<AppState>,
    axum::extract::ConnectInfo(addr): axum::extract::ConnectInfo<std::net::SocketAddr>,
) -> Result<impl IntoResponse, AppError> {
    let ip: IpAddr = addr.ip();

    match state.rate_limiter.check_key(&ip) {
        Ok(_) => {}
        Err(_) => {
            tracing::warn!("Rate limit exceeded for {ip}");
            return Err(AppError::RateLimited);
        }
    }

    let token = generate_csrf_token(&state.config.csrf_secret);
    Ok(Json(json!({ "data": { "csrf_token": token } })))
}
