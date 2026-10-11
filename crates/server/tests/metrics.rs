//! `/metrics` after some traffic.

mod common;

use std::collections::HashMap;

use axum::http::{StatusCode, header};
use common::{MODEL, app, get, post, send, send_json};
use serde_json::json;
use tower::ServiceExt;

/// Sample name with labels -> value, checking the format on the way.
fn parse(text: &str) -> HashMap<String, f64> {
    let mut samples = HashMap::new();
    let mut described = None;
    for line in text.lines() {
        if let Some(help) = line.strip_prefix("# HELP ") {
            described = Some(help.split(' ').next().unwrap().to_owned());
        } else if let Some(kind) = line.strip_prefix("# TYPE ") {
            let (name, kind) = kind.split_once(' ').unwrap();
            assert_eq!(
                Some(name),
                described.as_deref(),
                "TYPE follows HELP for the same metric"
            );
            assert!(kind == "counter" || kind == "gauge", "{line}");
            assert_eq!(name.ends_with("_total"), kind == "counter", "{line}");
        } else {
            let (name, value) = line.rsplit_once(' ').unwrap();
            assert!(name.starts_with(described.as_deref().unwrap()), "{line}");
            samples.insert(name.to_owned(), value.parse().unwrap());
        }
    }
    samples
}

#[tokio::test]
async fn counts_what_the_server_did() {
    let app = app();
    let response = app.clone().oneshot(get("/metrics")).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/plain; version=0.0.4")
    );

    let before = parse(&String::from_utf8(send(&app, get("/metrics")).await.1).unwrap());
    assert_eq!(before["temper_requests_total{outcome=\"completed\"}"], 0.0);
    assert_eq!(before[&format!("temper_model_loaded{{model=\"{MODEL}\"}}")], 0.0);

    let chat = json!({ "messages": [{ "role": "user", "content": "hello" }], "max_tokens": 10, "temperature": 0 });
    let mut prompt_tokens = 0;
    for _ in 0..2 {
        let (_, body) = send_json(&app, post("/v1/chat/completions", &chat)).await;
        prompt_tokens += body["usage"]["prompt_tokens"].as_u64().unwrap();
    }
    // One the engine refuses and one that never reaches it.
    let long = json!({ "messages": [{ "role": "user", "content": "word ".repeat(3000) }] });
    assert_eq!(
        send_json(&app, post("/v1/chat/completions", &long)).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send_json(&app, post("/v1/chat/completions", &json!({}))).await.0,
        StatusCode::BAD_REQUEST
    );

    let after = parse(&String::from_utf8(send(&app, get("/metrics")).await.1).unwrap());
    assert_eq!(after["temper_requests_total{outcome=\"completed\"}"], 2.0);
    assert_eq!(after["temper_requests_total{outcome=\"failed\"}"], 1.0);
    assert_eq!(after["temper_requests_total{outcome=\"cancelled\"}"], 0.0);
    assert_eq!(after["temper_requests_total{outcome=\"rejected\"}"], 0.0);
    assert_eq!(after["temper_completion_tokens_total"], 20.0);
    assert_eq!(after["temper_prompt_tokens_total"], prompt_tokens as f64);
    assert_eq!(
        after["temper_cached_prompt_tokens_total"],
        (prompt_tokens / 2 - 1) as f64
    );
    assert_eq!(after["temper_model_loads_total"], 1.0);
    assert_eq!(after[&format!("temper_model_loaded{{model=\"{MODEL}\"}}")], 1.0);
    assert_eq!(after["temper_requests_in_flight"], 0.0);
    assert!(after["temper_generation_seconds_total"] > 0.0 && after["temper_prompt_seconds_total"] > 0.0);
    assert!(after["temper_model_load_seconds_total"] > 0.0);
    assert_eq!(after.len(), 14);
}
