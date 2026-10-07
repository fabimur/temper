//! A server over the tiny chat fixture on the CPU backend, and requests against it
//! without a socket in between.

#![allow(dead_code)]

use std::path::PathBuf;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::Value;
use temper_backend_cpu::CpuBackend;
use temper_engine::service::{Engine, EngineConfig};
use temper_server::AppState;
use tower::ServiceExt;

pub const MODEL: &str = "tiny-chat";

pub fn config() -> EngineConfig {
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-chat/tiny-chat.gguf");
    EngineConfig::new(model)
}

pub fn state_with(config: EngineConfig) -> AppState {
    AppState::new(Engine::spawn(config, || Ok(CpuBackend::new())), MODEL)
}

pub fn app() -> Router {
    temper_server::router(state_with(config()))
}

pub fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

pub fn post(path: &str, body: &Value) -> Request<Body> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// Sends a request and waits for the whole response.
pub async fn send(app: &Router, request: Request<Body>) -> (StatusCode, Vec<u8>) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, body.to_vec())
}

pub async fn send_json(app: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let (status, body) = send(app, request).await;
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|err| panic!("not JSON ({err}): {}", String::from_utf8_lossy(&body)));
    (status, json)
}

/// The `data:` payloads of a server-sent event stream, in order.
pub fn sse_data(body: &[u8]) -> Vec<String> {
    let text = std::str::from_utf8(body).unwrap();
    text.split("\n\n")
        .filter_map(|event| event.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

/// Asserts a response is an error in OpenAI's shape and returns its message.
pub fn assert_error(response: &(StatusCode, Value), status: u16, kind: &str, code: &str) -> String {
    let (got, body) = response;
    assert_eq!(got.as_u16(), status, "{body}");
    let error = &body["error"];
    assert_eq!(
        (error["type"].as_str(), error["code"].as_str()),
        (Some(kind), Some(code)),
        "{body}"
    );
    assert!(error.get("param").is_some(), "{body}");
    error["message"].as_str().expect("an error message").to_owned()
}
