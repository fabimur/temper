//! `GET /metrics` in the Prometheus text format.

use std::fmt::Write;

use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::IntoResponse;
use temper_engine::service::Stats;

use crate::AppState;

const TEXT_FORMAT: &str = "text/plain; version=0.0.4; charset=utf-8";

pub async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (
        [(CONTENT_TYPE, TEXT_FORMAT)],
        render(state.engine().stats(), state.model()),
    )
}

fn render(stats: &Stats, model: &str) -> String {
    let mut out = String::new();
    let mut family = |name: &str, kind: &str, help: &str, samples: &[(&str, f64)]| {
        let _ = writeln!(out, "# HELP temper_{name} {help}");
        let _ = writeln!(out, "# TYPE temper_{name} {kind}");
        for (labels, value) in samples {
            let _ = writeln!(out, "temper_{name}{labels} {value}");
        }
    };
    let count = |counter| Stats::get(counter) as f64;
    let seconds = |micros| Stats::get(micros) as f64 / 1e6;

    family(
        "requests_total",
        "counter",
        "Requests by how they ended.",
        &[
            ("{outcome=\"completed\"}", count(&stats.completed)),
            ("{outcome=\"cancelled\"}", count(&stats.cancelled)),
            ("{outcome=\"failed\"}", count(&stats.failed)),
            ("{outcome=\"rejected\"}", count(&stats.rejected)),
        ],
    );
    family(
        "prompt_tokens_total",
        "counter",
        "Prompt tokens of the requests served.",
        &[("", count(&stats.prompt_tokens))],
    );
    family(
        "cached_prompt_tokens_total",
        "counter",
        "Prompt tokens that were already in the key/value cache.",
        &[("", count(&stats.cached_tokens))],
    );
    family(
        "completion_tokens_total",
        "counter",
        "Tokens generated.",
        &[("", count(&stats.completion_tokens))],
    );
    family(
        "queue_seconds_total",
        "counter",
        "Time requests spent waiting for earlier ones.",
        &[("", seconds(&stats.queued_micros))],
    );
    family(
        "prompt_seconds_total",
        "counter",
        "Time spent processing prompts.",
        &[("", seconds(&stats.prefill_micros))],
    );
    family(
        "generation_seconds_total",
        "counter",
        "Time spent generating tokens.",
        &[("", seconds(&stats.decode_micros))],
    );
    family(
        "model_loads_total",
        "counter",
        "Times the model was loaded.",
        &[("", count(&stats.model_loads))],
    );
    family(
        "model_load_seconds_total",
        "counter",
        "Time spent loading the model.",
        &[("", seconds(&stats.load_micros))],
    );
    family(
        "requests_in_flight",
        "gauge",
        "Requests waiting or being served.",
        &[("", count(&stats.in_flight))],
    );
    let labels = format!("{{model=\"{}\"}}", model.replace('\\', "\\\\").replace('"', "\\\""));
    family(
        "model_loaded",
        "gauge",
        "1 while the model is in memory.",
        &[(&labels, count(&stats.loaded))],
    );
    out
}
