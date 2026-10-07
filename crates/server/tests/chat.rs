//! `/v1/chat/completions` and the endpoints around it.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use common::{MODEL, app, assert_error, config, get, post, send, send_json, sse_data, state_with};
use serde_json::{Value, json};
use temper_engine::service::{EngineConfig, Stats};
use tower::ServiceExt;

fn hello(extra: Value) -> Value {
    let mut body = json!({
        "model": MODEL,
        "messages": [{ "role": "system", "content": "be brief" }, { "role": "user", "content": "hello" }],
        "temperature": 0,
        "max_tokens": 16,
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn completes_a_chat() {
    let app = app();
    let (status, body) = send_json(&app, post("/v1/chat/completions", &hello(json!({})))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], MODEL);
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(body["created"].as_u64().unwrap() > 1_700_000_000);

    let choices = body["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0]["index"], 0);
    assert_eq!(choices[0]["message"]["role"], "assistant");
    assert!(!choices[0]["message"]["content"].as_str().unwrap().is_empty());
    assert_eq!(choices[0]["finish_reason"], "length");

    let usage = &body["usage"];
    assert_eq!(usage["completion_tokens"], 16);
    let prompt = usage["prompt_tokens"].as_u64().unwrap();
    assert!(
        prompt > 10,
        "the template adds tokens around the two messages: {prompt}"
    );
    assert_eq!(usage["total_tokens"], prompt + 16);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);

    // The same request again: same text (temperature 0), new id, prompt from the cache.
    let (_, again) = send_json(&app, post("/v1/chat/completions", &hello(json!({})))).await;
    assert_eq!(again["choices"][0]["message"], choices[0]["message"]);
    assert_ne!(again["id"], body["id"]);
    assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], prompt - 1);
}

#[tokio::test]
async fn streams_the_same_text_in_chunks() {
    let app = app();
    let (_, whole) = send_json(&app, post("/v1/chat/completions", &hello(json!({})))).await;
    let expected = whole["choices"][0]["message"]["content"].as_str().unwrap();

    let request = post("/v1/chat/completions", &hello(json!({ "stream": true })));
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "text/event-stream");
    let body = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();

    let mut events = sse_data(&body);
    assert_eq!(events.pop().as_deref(), Some("[DONE]"));
    let chunks: Vec<Value> = events.iter().map(|data| serde_json::from_str(data).unwrap()).collect();
    assert!(chunks.len() >= 3, "{chunks:?}");
    for chunk in &chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!((&chunk["id"], &chunk["model"]), (&chunks[0]["id"], &json!(MODEL)));
        assert_eq!(chunk["choices"].as_array().unwrap().len(), 1);
        assert!(chunk.get("usage").is_none(), "usage was not asked for");
    }

    let (first, last) = (&chunks[0]["choices"][0], &chunks[chunks.len() - 1]["choices"][0]);
    assert_eq!(first["delta"], json!({ "role": "assistant", "content": "" }));
    assert_eq!(last["delta"], json!({}));
    assert_eq!(last["finish_reason"], "length");
    let middle = &chunks[1..chunks.len() - 1];
    assert!(
        middle
            .iter()
            .all(|chunk| chunk["choices"][0]["finish_reason"].is_null())
    );
    let text: String = middle
        .iter()
        .map(|chunk| chunk["choices"][0]["delta"]["content"].as_str().unwrap())
        .collect();
    assert_eq!(text, expected);
}

#[tokio::test]
async fn streams_usage_when_asked() {
    let body = hello(json!({ "stream": true, "stream_options": { "include_usage": true } }));
    let (_, body) = send(&app(), post("/v1/chat/completions", &body)).await;
    let mut events = sse_data(&body);
    assert_eq!(events.pop().as_deref(), Some("[DONE]"));
    let chunks: Vec<Value> = events.iter().map(|data| serde_json::from_str(data).unwrap()).collect();

    let (last, rest) = chunks.split_last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 16);
    assert_eq!(
        last["usage"]["total_tokens"].as_u64().unwrap(),
        last["usage"]["prompt_tokens"].as_u64().unwrap() + 16
    );
    assert!(
        rest.iter()
            .all(|chunk| chunk["usage"].is_null() && chunk.get("usage").is_some())
    );
    assert_eq!(rest[rest.len() - 1]["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn stops_at_stop_strings_and_seeds_sampling() {
    let app = app();
    let (_, free) = send_json(&app, post("/v1/chat/completions", &hello(json!({ "max_tokens": 40 })))).await;
    let text = free["choices"][0]["message"]["content"].as_str().unwrap();

    // A stop string taken from the middle of what the model says anyway.
    let chars: Vec<char> = text.chars().collect();
    let stop: String = chars[chars.len() / 2..chars.len() / 2 + 3].iter().collect();
    let body = hello(json!({ "max_tokens": 40, "stop": [stop] }));
    let (_, stopped) = send_json(&app, post("/v1/chat/completions", &body)).await;
    let shorter = stopped["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(stopped["choices"][0]["finish_reason"], "stop");
    assert_eq!(shorter, text.split(&stop).next().unwrap());

    // With a temperature, the seed decides.
    let sampled = |seed: u64| hello(json!({ "temperature": 1.5, "seed": seed, "max_tokens": 24 }));
    let (_, a) = send_json(&app, post("/v1/chat/completions", &sampled(7))).await;
    let (_, b) = send_json(&app, post("/v1/chat/completions", &sampled(7))).await;
    let (_, c) = send_json(&app, post("/v1/chat/completions", &sampled(8))).await;
    assert_eq!(a["choices"][0]["message"], b["choices"][0]["message"]);
    assert_ne!(a["choices"][0]["message"], c["choices"][0]["message"]);
}

#[tokio::test]
async fn lists_the_model_and_reports_health() {
    let app = app();
    let (status, models) = send_json(&app, get("/v1/models")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"].as_array().unwrap().len(), 1);
    assert_eq!(models["data"][0]["id"], MODEL);
    assert_eq!(models["data"][0]["object"], "model");

    let (status, model) = send_json(&app, get(&format!("/v1/models/{MODEL}"))).await;
    assert_eq!((status, &model), (StatusCode::OK, &models["data"][0]));
    assert_error(
        &send_json(&app, get("/v1/models/gpt-4o")).await,
        404,
        "invalid_request_error",
        "model_not_found",
    );

    let (status, health) = send_json(&app, get("/health")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        health,
        json!({ "status": "ok", "model": MODEL, "loaded": false, "in_flight": 0 })
    );
    send_json(&app, post("/v1/chat/completions", &hello(json!({})))).await;
    let (_, health) = send_json(&app, get("/health")).await;
    assert_eq!(health["loaded"], true);
}

#[tokio::test]
async fn bad_requests_are_400s() {
    let app = app();
    let chat = |body: Value| send_json(&app, post("/v1/chat/completions", &body));
    let invalid = ("invalid_request_error", "invalid_request");

    let not_json = Request::post("/v1/chat/completions")
        .body(Body::from("{not json"))
        .unwrap();
    let message = assert_error(&send_json(&app, not_json).await, 400, invalid.0, invalid.1);
    assert!(message.contains("invalid request body"), "{message}");

    let message = assert_error(&chat(json!({ "model": MODEL })).await, 400, invalid.0, invalid.1);
    assert!(message.contains("messages"), "{message}");
    assert_error(&chat(json!({ "messages": [] })).await, 400, invalid.0, invalid.1);
    assert_error(
        &chat(hello(json!({ "temperature": 9 }))).await,
        400,
        invalid.0,
        invalid.1,
    );
    assert_error(&chat(hello(json!({ "n": 3 }))).await, 400, invalid.0, invalid.1);
    assert_error(
        &chat(hello(json!({ "stream": true, "max_tokens": 0 }))).await,
        400,
        invalid.0,
        invalid.1,
    );

    // The fixture's context is 2048 tokens. Streaming or not, this is refused
    // before anything is sent.
    let long = "word ".repeat(3000);
    for stream in [false, true] {
        let body = json!({ "messages": [{ "role": "user", "content": long }], "stream": stream });
        let message = assert_error(&chat(body).await, 400, invalid.0, invalid.1);
        assert!(message.contains("the context holds 2048"), "{message}");
    }
}

#[tokio::test]
async fn unknown_models_and_paths_are_404s() {
    let app = app();
    let other = hello(json!({ "model": "gpt-4o" }));
    let message = assert_error(
        &send_json(&app, post("/v1/chat/completions", &other)).await,
        404,
        "invalid_request_error",
        "model_not_found",
    );
    assert!(message.contains("gpt-4o"), "{message}");

    // Leaving the model out is fine: there is only one.
    let mut unnamed = hello(json!({}));
    unnamed.as_object_mut().unwrap().remove("model");
    assert_eq!(
        send_json(&app, post("/v1/chat/completions", &unnamed)).await.0,
        StatusCode::OK
    );

    for path in ["/v1/embeddings", "/nothing/here", "/"] {
        assert_error(
            &send_json(&app, get(path)).await,
            404,
            "invalid_request_error",
            "unknown_url",
        );
    }
    let response = send_json(&app, get("/v1/chat/completions")).await;
    assert_error(&response, 405, "invalid_request_error", "method_not_allowed");
}

#[tokio::test]
async fn a_full_queue_is_a_429() {
    let state = state_with(EngineConfig {
        queue_depth: 1,
        ..config()
    });
    let app = temper_server::router(state.clone());
    // No max_tokens: each of these keeps the engine busy for the whole context.
    let long = || {
        let body = json!({ "messages": [{ "role": "user", "content": "hello" }], "temperature": 0, "stream": true });
        post("/v1/chat/completions", &body)
    };

    // The first is being served once its response starts. The second waits in the queue.
    let serving = app.clone().oneshot(long()).await.unwrap();
    let waiting = tokio::spawn(app.clone().oneshot(long()));
    let stats = state.engine().stats();
    while Stats::get(&stats.in_flight) < 2 {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }

    let response = app.clone().oneshot(long()).await.unwrap();
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    let status = response.status();
    let body = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    assert_error(
        &(status, serde_json::from_slice(&body).unwrap()),
        429,
        "rate_limit_error",
        "queue_full",
    );

    // Once the others are gone there is room again.
    drop(serving);
    waiting.abort();
    while Stats::get(&stats.in_flight) > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    let (status, _) = send_json(&app, post("/v1/chat/completions", &hello(json!({})))).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn a_model_that_cannot_load_is_a_503() {
    let app = temper_server::router(state_with(EngineConfig::new("/nonexistent/model.gguf")));
    for stream in [false, true] {
        let response = send_json(&app, post("/v1/chat/completions", &hello(json!({ "stream": stream })))).await;
        let message = assert_error(&response, 503, "server_error", "model_unavailable");
        assert!(message.contains("failed to load"), "{message}");
    }
    // The server itself is fine.
    assert_eq!(send_json(&app, get("/health")).await.0, StatusCode::OK);
}
