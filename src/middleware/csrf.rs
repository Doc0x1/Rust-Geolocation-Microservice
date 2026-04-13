use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use chrono::Utc;
use hmac::{Hmac, Mac};
use rand::RngCore;
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

/// Generates a CSRF token: `{base64_random}:{unix_ts}:{hmac_hex}`
pub fn generate_csrf_token(secret: &str) -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    let token_b64 = URL_SAFE_NO_PAD.encode(bytes);
    let timestamp = Utc::now().timestamp();
    let message = format!("{token_b64}:{timestamp}");

    let signature = sign(&message, secret);
    format!("{message}:{signature}")
}

/// Validates CSRF token. Returns false on bad format, expired (>30 min), or bad signature.
pub fn validate_csrf_token(token: &str, secret: &str) -> bool {
    let parts: Vec<&str> = token.splitn(3, ':').collect();
    if parts.len() != 3 {
        tracing::warn!("CSRF token bad format");
        return false;
    }

    let (token_b64, timestamp_str, signature) = (parts[0], parts[1], parts[2]);

    let timestamp = match timestamp_str.parse::<i64>() {
        Ok(t) => t,
        Err(_) => {
            tracing::warn!("CSRF token bad timestamp");
            return false;
        }
    };

    let now = Utc::now().timestamp();
    if now - timestamp > 30 * 60 {
        tracing::warn!("CSRF token expired");
        return false;
    }

    let message = format!("{token_b64}:{timestamp_str}");
    let expected = sign(&message, secret);

    // Constant-time comparison
    constant_time_eq(signature.as_bytes(), expected.as_bytes())
}

fn sign(message: &str, secret: &str) -> String {
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())
        .expect("HMAC accepts any key length");
    mac.update(message.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut result = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        result |= x ^ y;
    }
    result == 0
}
