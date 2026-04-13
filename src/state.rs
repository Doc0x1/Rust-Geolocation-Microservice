use std::sync::Arc;

use governor::{DefaultKeyedRateLimiter, Quota, RateLimiter};
use std::net::IpAddr;
use std::num::NonZeroU32;

use crate::{config::Config, services::{geocoding::Geocoder, model::GeoCLIPModel}};

#[derive(Clone)]
pub struct AppState {
    pub model: Arc<GeoCLIPModel>,
    pub geocoder: Arc<Geocoder>,
    pub config: Arc<Config>,
    /// 10 req/min per IP — shared across csrf-token and geolocate routes
    pub rate_limiter: Arc<DefaultKeyedRateLimiter<IpAddr>>,
}

impl AppState {
    pub fn new(model: GeoCLIPModel, config: Config) -> Self {
        let quota = Quota::per_minute(NonZeroU32::new(10).unwrap());
        Self {
            model: Arc::new(model),
            geocoder: Arc::new(Geocoder::new()),
            config: Arc::new(config),
            rate_limiter: Arc::new(RateLimiter::keyed(quota)),
        }
    }
}
