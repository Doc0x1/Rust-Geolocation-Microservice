mod config;
mod error;
mod middleware;
mod routes;
mod services;
mod state;

use anyhow::Result;
use axum::http::{HeaderName, HeaderValue, Method};
use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer, trace::TraceLayer};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

use config::Config;
use services::model::GeoCLIPModel;
use state::AppState;

#[tokio::main]
async fn main() -> Result<()> {
    // Load .env if present (non-fatal)
    let _ = dotenvy::dotenv();

    // Init tracing
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()))
        .with(tracing_subscriber::fmt::layer())
        .init();

    // Load config — fail fast on missing required vars
    let config = Config::from_env()?;
    let port = config.port;

    // Load ML model before accepting requests
    tracing::info!("Loading GeoCLIP model...");
    let model = GeoCLIPModel::load(
        &config.model_path,
        &config.gallery_path,
        &config.embeddings_path,
    )?;

    let state = AppState::new(model, config);

    // CORS layer
    let allowed_origin = state.config.allowed_origin.clone();
    let cors = CorsLayer::new()
        .allow_origin([
            HeaderValue::from_str(&allowed_origin)
                .unwrap_or_else(|_| HeaderValue::from_static("http://localhost:3000")),
            HeaderValue::from_static("https://hacknexus.io"),
        ])
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            HeaderName::from_static("content-type"),
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("x-csrf-token"),
        ]);

    let app = routes::router(state)
        .layer(RequestBodyLimitLayer::new(5 * 1024 * 1024))
        .layer(cors)
        .layer(TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;
    tracing::info!("Listening on 0.0.0.0:{port}");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await?;

    Ok(())
}
