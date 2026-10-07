//! `POST /v1/chat/completions` and `POST /v1/completions`.

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use temper_engine::service::{Event, Prompt, Request};

use crate::AppState;
use crate::error::ApiError;
use crate::reply::{ChunkStream, Kind};
use crate::types::{ChatRequest, CompletionRequest, Options, parse};

pub async fn chat(State(state): State<AppState>, body: Bytes) -> Result<Response, ApiError> {
    let request: ChatRequest = parse(&body)?;
    state.check_model(request.model.as_deref())?;
    let prompt = Prompt::Chat(request.messages()?);
    respond(&state, Kind::Chat, prompt, request.options).await
}

/// The older endpoint: the prompt is continued as it is, with no chat template.
pub async fn text(State(state): State<AppState>, body: Bytes) -> Result<Response, ApiError> {
    let request: CompletionRequest = parse(&body)?;
    state.check_model(request.model.as_deref())?;
    let CompletionRequest { prompt, options, .. } = request;
    respond(&state, Kind::Text, Prompt::Text(prompt.single()?), options).await
}

/// Queues the prompt and answers with its completion, whole or as a stream.
async fn respond(state: &AppState, kind: Kind, prompt: Prompt, options: Options) -> Result<Response, ApiError> {
    let streaming = options.streaming();
    let include_usage = options.include_usage();
    let params = options.params()?;

    let mut events = state.engine().submit(Request { prompt, params })?;
    // Nothing is sent until the engine has accepted the prompt, so that a prompt
    // it refuses is still an ordinary error response, streaming or not.
    match events.recv().await {
        Some(Event::Started { .. }) => {}
        Some(Event::Error(error)) => return Err(error.into()),
        _ => return Err(ApiError::internal("the engine dropped the request")),
    }

    let reply = state.reply(kind);
    if streaming {
        let stream = ChunkStream::new(reply, events, include_usage);
        return Ok(Sse::new(stream).keep_alive(KeepAlive::default()).into_response());
    }

    let mut text = String::new();
    loop {
        match events.recv().await {
            Some(Event::Text(piece)) => text.push_str(&piece),
            Some(Event::Done(summary)) => {
                tracing::info!(
                    id = %reply.id,
                    prompt_tokens = summary.prompt_tokens,
                    cached_tokens = summary.cached_tokens,
                    completion_tokens = summary.completion_tokens,
                    finish_reason = summary.finish_reason.as_str(),
                    "request finished"
                );
                return Ok(Json(reply.whole(&text, &summary)).into_response());
            }
            Some(Event::Error(error)) => return Err(error.into()),
            Some(Event::Started { .. }) => {}
            None => {
                return Err(ApiError::internal(
                    "the engine stopped before the response was complete",
                ));
            }
        }
    }
}
