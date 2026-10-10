//! An optional API key, checked the way OpenAI clients send it:
//! `Authorization: Bearer <key>`.

use std::hint::black_box;

use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::AppState;
use crate::error::ApiError;

pub async fn require_key(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let Some(expected) = state.api_key() else {
        return next.run(request).await;
    };
    let given = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    match given {
        Some(key) if constant_time_eq(key.as_bytes(), expected.as_bytes()) => next.run(request).await,
        Some(_) => ApiError::unauthorized("incorrect API key").into_response(),
        None => ApiError::unauthorized("missing API key: send it as `Authorization: Bearer <key>`").into_response(),
    }
}

/// Whether `given` is `expected`, in a time that depends on the length of `given`
/// and on nothing else. An ordinary comparison stops at the first byte that
/// differs, which lets someone who can time requests guess the key byte by byte.
fn constant_time_eq(given: &[u8], expected: &[u8]) -> bool {
    let mut difference = given.len() ^ expected.len();
    for (i, &byte) in given.iter().enumerate() {
        // Past the end of the key there is nothing right to compare with; any
        // byte will do, the lengths already differ.
        let other = expected.get(i % expected.len().max(1)).copied().unwrap_or(0);
        difference |= usize::from(black_box(byte) ^ black_box(other));
    }
    black_box(difference) == 0
}

#[cfg(test)]
mod tests {
    use super::constant_time_eq;

    #[test]
    fn only_the_exact_key_matches() {
        assert!(constant_time_eq(b"sk-secret", b"sk-secret"));
        for wrong in [
            "",
            "s",
            "sk-secre",
            "sk-secret!",
            "sk-secreT",
            "Sk-secret",
            "sk-secretsk-secret",
        ] {
            assert!(!constant_time_eq(wrong.as_bytes(), b"sk-secret"), "{wrong:?}");
        }
        assert!(constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"x", b""));
    }
}
