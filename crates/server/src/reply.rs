//! Response bodies, whole and in chunks.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::response::sse;
use futures_core::Stream;
use serde_json::{Value, json};
use temper_engine::service::{Event, Summary};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::error::ApiError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Text,
}

/// What every body of one response repeats.
#[derive(Debug, Clone)]
pub struct Reply {
    pub kind: Kind,
    pub id: String,
    pub created: u64,
    pub model: String,
}

fn usage(summary: &Summary) -> Value {
    json!({
        "prompt_tokens": summary.prompt_tokens,
        "completion_tokens": summary.completion_tokens,
        "total_tokens": summary.prompt_tokens + summary.completion_tokens,
        "prompt_tokens_details": { "cached_tokens": summary.cached_tokens },
    })
}

impl Reply {
    /// The body of a response that is not streamed.
    pub fn whole(&self, text: &str, summary: &Summary) -> Value {
        let finish_reason = summary.finish_reason.as_str();
        let (object, choice) = match self.kind {
            Kind::Chat => (
                "chat.completion",
                json!({
                    "index": 0,
                    "message": { "role": "assistant", "content": text, "refusal": null },
                    "logprobs": null,
                    "finish_reason": finish_reason,
                }),
            ),
            Kind::Text => (
                "text_completion",
                json!({ "index": 0, "text": text, "logprobs": null, "finish_reason": finish_reason }),
            ),
        };
        json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "choices": [choice],
            "usage": usage(summary),
        })
    }

    fn chunk(&self, choices: Value) -> Value {
        let object = match self.kind {
            Kind::Chat => "chat.completion.chunk",
            Kind::Text => "text_completion",
        };
        json!({ "id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices })
    }

    /// The chunk that opens a chat stream. Text streams have nothing to open with.
    fn opening(&self) -> Option<Value> {
        let delta = json!({ "role": "assistant", "content": "" });
        (self.kind == Kind::Chat)
            .then(|| self.chunk(json!([{ "index": 0, "delta": delta, "logprobs": null, "finish_reason": null }])))
    }

    fn text(&self, text: &str) -> Value {
        self.chunk(match self.kind {
            Kind::Chat => {
                json!([{ "index": 0, "delta": { "content": text }, "logprobs": null, "finish_reason": null }])
            }
            Kind::Text => json!([{ "index": 0, "text": text, "logprobs": null, "finish_reason": null }]),
        })
    }

    fn closing(&self, finish_reason: &str) -> Value {
        self.chunk(match self.kind {
            Kind::Chat => json!([{ "index": 0, "delta": {}, "logprobs": null, "finish_reason": finish_reason }]),
            Kind::Text => json!([{ "index": 0, "text": "", "logprobs": null, "finish_reason": finish_reason }]),
        })
    }
}

/// The engine's events as server-sent events.
///
/// Dropping the stream drops the engine's channel with it, which is what cancels
/// the generation when a client goes away.
pub struct ChunkStream {
    reply: Reply,
    events: UnboundedReceiver<Event>,
    include_usage: bool,
    /// Translated and not sent yet. One engine event can be several chunks.
    pending: VecDeque<sse::Event>,
    finished: bool,
}

impl ChunkStream {
    pub fn new(reply: Reply, events: UnboundedReceiver<Event>, include_usage: bool) -> Self {
        let mut stream = Self {
            reply,
            events,
            include_usage,
            pending: VecDeque::new(),
            finished: false,
        };
        if let Some(opening) = stream.reply.opening() {
            stream.push(opening);
        }
        stream
    }

    fn push(&mut self, mut chunk: Value) {
        // With usage requested, every chunk but the one that carries it says null.
        if self.include_usage && chunk.get("usage").is_none() && chunk.get("error").is_none() {
            chunk["usage"] = Value::Null;
        }
        self.pending.push_back(sse::Event::default().data(chunk.to_string()));
    }

    fn finish(&mut self) {
        self.pending.push_back(sse::Event::default().data("[DONE]"));
        self.finished = true;
    }

    fn translate(&mut self, event: Option<Event>) {
        match event {
            Some(Event::Text(text)) => self.push(self.reply.text(&text)),
            Some(Event::Done(summary)) => {
                tracing::info!(
                    id = %self.reply.id,
                    prompt_tokens = summary.prompt_tokens,
                    cached_tokens = summary.cached_tokens,
                    completion_tokens = summary.completion_tokens,
                    finish_reason = summary.finish_reason.as_str(),
                    "stream finished"
                );
                self.push(self.reply.closing(summary.finish_reason.as_str()));
                if self.include_usage {
                    let mut last = self.reply.chunk(json!([]));
                    last["usage"] = usage(&summary);
                    self.push(last);
                }
                self.finish();
            }
            // The status line is long gone, so the error travels as an event.
            Some(Event::Error(error)) => {
                self.push(ApiError::from(error).body());
                self.finish();
            }
            Some(Event::Started { .. }) => {}
            None => {
                self.push(ApiError::internal("the engine stopped before the response was complete").body());
                self.finish();
            }
        }
    }
}

impl Stream for ChunkStream {
    type Item = Result<sse::Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            if self.finished {
                return Poll::Ready(None);
            }
            match self.events.poll_recv(cx) {
                Poll::Ready(event) => self.translate(event),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}
