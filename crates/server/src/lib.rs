//! An HTTP API that OpenAI clients can talk to, in front of one engine.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::Uri;
use axum::routing::{get, post};
use axum::{Json, Router, middleware};
use serde_json::{Value, json};
use temper_engine::service::{Engine, Stats};
use tokio::net::TcpListener;

mod auth;
mod completions;
pub mod error;
mod metrics;
mod reply;
mod types;

use error::ApiError;
use reply::{Kind, Reply};

/// Request bodies above this are refused. A full context of text is far below it.
const MAX_BODY_BYTES: usize = 16 << 20;

/// What the handlers share. Cheap to clone.
#[derive(Clone)]
pub struct AppState {
    engine: Engine,
    /// The id the model is served under.
    model: Arc<str>,
    /// When the server started, in seconds since the epoch.
    created: u64,
    requests: Arc<AtomicU64>,
    /// If set, requests to the API have to carry it.
    api_key: Option<Arc<str>>,
}

impl AppState {
    pub fn new(engine: Engine, model: &str) -> Self {
        Self {
            engine,
            model: model.into(),
            created: unix_seconds(),
            requests: Arc::default(),
            api_key: None,
        }
    }

    /// Requires this key on everything under `/v1`. An empty key means no key.
    pub fn with_api_key(mut self, key: Option<&str>) -> Self {
        self.api_key = key.filter(|key| !key.is_empty()).map(Arc::from);
        self
    }

    fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Requests may leave the model out, but may not ask for another one.
    fn check_model(&self, requested: Option<&str>) -> Result<(), ApiError> {
        match requested {
            Some(name) if !name.is_empty() && name != &*self.model => Err(ApiError::model_not_found(name)),
            _ => Ok(()),
        }
    }

    fn reply(&self, kind: Kind) -> Reply {
        let number = self.requests.fetch_add(1, Ordering::Relaxed);
        let prefix = match kind {
            Kind::Chat => "chatcmpl",
            Kind::Text => "cmpl",
        };
        Reply {
            kind,
            // Unique for this server: when it started and a counter.
            id: format!("{prefix}-{:x}{number:08x}", self.created),
            created: unix_seconds(),
            model: self.model.to_string(),
        }
    }

    fn model_object(&self) -> Value {
        json!({ "id": &*self.model, "object": "model", "created": self.created, "owned_by": "temper" })
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

pub fn router(state: AppState) -> Router {
    let api = Router::new()
        .route("/chat/completions", post(completions::chat))
        .route("/completions", post(completions::text))
        .route("/models", get(list_models))
        .route("/models/{id}", get(get_model))
        // Health checks and paths that do not exist are answered without a key.
        .route_layer(middleware::from_fn_with_state(state.clone(), auth::require_key));
    Router::new()
        .nest("/v1", api)
        .route("/health", get(health))
        .route("/metrics", get(metrics::metrics))
        .fallback(|uri: Uri| async move { ApiError::no_such_route(uri.path()) })
        .method_not_allowed_fallback(|| async { ApiError::method_not_allowed() })
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

/// Serves the API on `listener` until the task is dropped.
pub async fn serve(listener: TcpListener, state: AppState) -> std::io::Result<()> {
    axum::serve(listener, router(state)).await
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "object": "list", "data": [state.model_object()] }))
}

async fn get_model(State(state): State<AppState>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    if id == *state.model {
        Ok(Json(state.model_object()))
    } else {
        Err(ApiError::model_not_found(&id))
    }
}

/// Answers as long as the server is up, whether or not the model is in memory.
async fn health(State(state): State<AppState>) -> Json<Value> {
    let stats = state.engine.stats();
    Json(json!({
        "status": "ok",
        "model": &*state.model,
        "loaded": Stats::get(&stats.loaded) == 1,
        "in_flight": Stats::get(&stats.in_flight),
    }))
}
