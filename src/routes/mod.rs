pub mod csrf;
pub mod geolocate;
pub mod health;

use axum::{middleware, routing::get, routing::post, Router};

use crate::{middleware::auth::require_api_key, state::AppState};

/// Builds the full router. Accepts state so middleware can access it.
pub fn router(state: AppState) -> Router {
    let protected = Router::new()
        .route("/api/v1/csrf-token", get(csrf::get_csrf_token))
        .route("/api/v1/geolocate", post(geolocate::geolocate_image))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ));

    Router::new()
        .route("/api/v1/health", get(health::health_check))
        .merge(protected)
        .with_state(state)
}
