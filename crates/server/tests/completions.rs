//! `/v1/completions`: raw text in, its continuation out.

mod common;

use axum::http::StatusCode;
use common::{MODEL, app, assert_error, post, send, send_json, sse_data};
use serde_json::{Value, json};

fn request(extra: Value) -> Value {
    let mut body = json!({ "model": MODEL, "prompt": "Once upon a time", "temperature": 0, "max_tokens": 12 });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn completes_text() {
    let app = app();
    let (status, body) = send_json(&app, post("/v1/completions", &request(json!({})))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["object"], "text_completion");
    assert!(body["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(body["choices"].as_array().unwrap().len(), 1);
    assert!(!body["choices"][0]["text"].as_str().unwrap().is_empty());
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 12);

    // No chat template: the prompt is the text and nothing else. The same words as
    // a chat message take more tokens and give another answer.
    let prompt_tokens = body["usage"]["prompt_tokens"].as_u64().unwrap();
    let chat =
        json!({ "messages": [{ "role": "user", "content": "Once upon a time" }], "temperature": 0, "max_tokens": 12 });
    let (_, chat) = send_json(&app, post("/v1/chat/completions", &chat)).await;
    assert!(chat["usage"]["prompt_tokens"].as_u64().unwrap() > prompt_tokens);
    assert_ne!(chat["choices"][0]["message"]["content"], body["choices"][0]["text"]);
}

#[tokio::test]
async fn streams_text() {
    let app = app();
    let (_, whole) = send_json(&app, post("/v1/completions", &request(json!({})))).await;
    let (status, body) = send(&app, post("/v1/completions", &request(json!({ "stream": true })))).await;
    assert_eq!(status, StatusCode::OK);

    let mut events = sse_data(&body);
    assert_eq!(events.pop().as_deref(), Some("[DONE]"));
    let chunks: Vec<Value> = events.iter().map(|data| serde_json::from_str(data).unwrap()).collect();
    assert!(chunks.iter().all(|chunk| chunk["object"] == "text_completion"));
    let (last, rest) = chunks.split_last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert!(rest.iter().all(|chunk| chunk["choices"][0]["finish_reason"].is_null()));
    let text: String = chunks
        .iter()
        .map(|chunk| chunk["choices"][0]["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, whole["choices"][0]["text"].as_str().unwrap());
}

#[tokio::test]
async fn refuses_what_it_cannot_do() {
    let app = app();
    let invalid = ("invalid_request_error", "invalid_request");
    let two = request(json!({ "prompt": ["one", "two"] }));
    assert_error(
        &send_json(&app, post("/v1/completions", &two)).await,
        400,
        invalid.0,
        invalid.1,
    );
    let empty = request(json!({ "prompt": "" }));
    assert_error(
        &send_json(&app, post("/v1/completions", &empty)).await,
        400,
        invalid.0,
        invalid.1,
    );
    let other = request(json!({ "model": "davinci-002" }));
    assert_error(
        &send_json(&app, post("/v1/completions", &other)).await,
        404,
        invalid.0,
        "model_not_found",
    );
}
