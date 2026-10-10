//! The optional bearer token.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use common::{MODEL, assert_error, config, get, send_json, state_with};
use serde_json::json;

fn with_key(mut request: Request<Body>, value: &str) -> Request<Body> {
    request
        .headers_mut()
        .insert(header::AUTHORIZATION, value.parse().unwrap());
    request
}

fn chat() -> Request<Body> {
    let body = json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 4 });
    common::post("/v1/chat/completions", &body)
}

#[tokio::test]
async fn the_api_needs_the_key_when_one_is_set() {
    let app = temper_server::router(state_with(config()).with_api_key(Some("sk-test-key")));
    let unauthorized = ("invalid_request_error", "invalid_api_key");

    let message = assert_error(&send_json(&app, chat()).await, 401, unauthorized.0, unauthorized.1);
    assert!(message.contains("missing"), "{message}");
    for wrong in [
        "Bearer sk-test-kez",
        "Bearer sk-test-key2",
        "Bearer ",
        "sk-test-key",
        "Basic sk-test-key",
    ] {
        assert_error(
            &send_json(&app, with_key(chat(), wrong)).await,
            401,
            unauthorized.0,
            unauthorized.1,
        );
        assert_error(
            &send_json(&app, with_key(get("/v1/models"), wrong)).await,
            401,
            unauthorized.0,
            unauthorized.1,
        );
    }

    let (status, body) = send_json(&app, with_key(chat(), "Bearer sk-test-key")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        send_json(&app, with_key(get("/v1/models"), "Bearer sk-test-key"))
            .await
            .0,
        StatusCode::OK
    );

    // Not behind the key: health, and the 404 for paths that do not exist.
    assert_eq!(send_json(&app, get("/health")).await.0, StatusCode::OK);
    assert_eq!(send_json(&app, get("/v1/nothing")).await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn without_a_key_everything_is_open() {
    for key in [None, Some("")] {
        let app = temper_server::router(state_with(config()).with_api_key(key));
        assert_eq!(send_json(&app, chat()).await.0, StatusCode::OK);
        // A key the client sends anyway does no harm.
        assert_eq!(
            send_json(&app, with_key(chat(), "Bearer whatever")).await.0,
            StatusCode::OK
        );
    }
}
