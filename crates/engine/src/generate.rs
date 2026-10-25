//! The generation loop: prompt in, text out, one token at a time.

use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use temper_core::{Backend, DType, KvCache};
use temper_models::{Llama, ModelConfig};

use crate::detokenizer::{Detokenize, StreamDecoder};
use crate::error::{EngineError, Result};
use crate::sampler::{Sampler, SamplerConfig};
use crate::stop::StopMatcher;

/// How many tokens of key/value cache fit in `budget_bytes`, capped at the context
/// length the model was trained with.
pub fn kv_capacity(config: &ModelConfig, budget_bytes: u64, dtype: DType) -> usize {
    let (_, element_bytes) = dtype.block();
    // Keys and values, for every layer.
    let bytes_per_token = (2 * config.n_layers * config.kv_width() * element_bytes) as u64;
    let tokens = budget_bytes / bytes_per_token.max(1);
    tokens.min(config.context_length as u64) as usize
}

/// One sequence: its key/value cache and the tokens that are in it.
///
/// Keeping the tokens lets the next request skip whatever prefix it shares with the
/// previous one. In a chat that is the whole conversation so far, so each turn only
/// pays for its new message.
pub struct Session<B: Backend> {
    cache: KvCache<B>,
    tokens: Vec<u32>,
}

impl<B: Backend> Session<B> {
    pub fn new(model: &Llama<B>, backend: &B, capacity: usize) -> Result<Self> {
        Ok(Self {
            cache: model.new_cache(backend, capacity)?,
            tokens: Vec::new(),
        })
    }

    /// The tokens currently in the cache.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.tokens.clear();
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    /// Generation ends when the output contains any of these. The stop string itself
    /// is not part of the output.
    pub stop: Vec<String>,
    /// Prompts longer than this are fed to the model in pieces. Attention scores
    /// take rows x heads x context of memory, which for a whole 4k prompt at once
    /// is gigabytes; in pieces it stays small and the result is the same.
    pub prefill_chunk: usize,
    /// Keep going after an end-of-turn token, for benchmarks that need a fixed
    /// number of tokens. What comes after it is not meant to be read.
    pub ignore_eos: bool,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            sampler: SamplerConfig::default(),
            stop: Vec::new(),
            prefill_chunk: 512,
            ignore_eos: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model produced an end-of-turn token, or a stop string matched.
    Stop,
    /// `max_tokens` was reached, or the context filled up.
    Length,
    /// The caller asked to stop.
    Cancelled,
}

impl FinishReason {
    /// The name the OpenAI API uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Generation {
    pub text: String,
    pub prompt_tokens: usize,
    /// How many of the prompt tokens were already in the session's cache.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
    /// Time to process the prompt, up to the first logits.
    pub prefill: Duration,
    /// Time spent generating after that.
    pub decode: Duration,
}

/// Generates a continuation of `prompt`.
///
/// `on_token` is called once per generated token with the text that token completed
/// (often empty: text is held while a character or a possible stop string is
/// incomplete). Returning `Break` cancels generation at that point.
pub fn generate<B: Backend, D: Detokenize>(
    model: &Llama<B>,
    backend: &B,
    detokenizer: D,
    session: &mut Session<B>,
    prompt: &[u32],
    params: &GenerateParams,
    on_token: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Generation> {
    generate_until(
        model,
        backend,
        detokenizer,
        session,
        prompt,
        params,
        &|| false,
        on_token,
    )
}

/// [`generate`], for callers that may lose interest before the first token.
///
/// `cancelled` is asked between the pieces of the prompt and before every token.
/// Once it says yes the generation ends as [`FinishReason::Cancelled`], and
/// whatever made it into the cache stays there for the next request to reuse.
#[allow(clippy::too_many_arguments)]
pub fn generate_until<B: Backend, D: Detokenize>(
    model: &Llama<B>,
    backend: &B,
    detokenizer: D,
    session: &mut Session<B>,
    prompt: &[u32],
    params: &GenerateParams,
    cancelled: &dyn Fn() -> bool,
    mut on_token: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Generation> {
    if prompt.is_empty() {
        return Err(EngineError::EmptyPrompt);
    }
    if prompt.len() >= session.capacity() {
        return Err(EngineError::PromptTooLong {
            tokens: prompt.len(),
            capacity: session.capacity(),
        });
    }

    // Reuse the cached prefix, but always run at least the last token: its logits
    // are what the first sample comes from.
    let shared = session.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let cached = shared.min(prompt.len() - 1);
    session.cache.truncate(cached);
    session.tokens.truncate(cached);

    let started = Instant::now();
    let mut logits = Vec::new();
    for chunk in prompt[cached..].chunks(params.prefill_chunk.max(1)) {
        if cancelled() {
            return Ok(Generation {
                text: String::new(),
                prompt_tokens: prompt.len(),
                cached_tokens: cached,
                completion_tokens: 0,
                finish_reason: FinishReason::Cancelled,
                prefill: started.elapsed(),
                decode: Duration::ZERO,
            });
        }
        logits = model.forward(backend, chunk, &mut session.cache)?;
        session.tokens.extend_from_slice(chunk);
    }
    let prefill = started.elapsed();

    let mut sampler = Sampler::new(params.sampler.clone());
    let mut decoder = StreamDecoder::new(detokenizer);
    let mut stops = StopMatcher::new(&params.stop);
    let mut text = String::new();
    let mut completion_tokens = 0;
    let mut stop_string_matched = false;

    let started = Instant::now();
    let finish_reason = loop {
        if completion_tokens >= params.max_tokens {
            break FinishReason::Length;
        }
        if cancelled() {
            break FinishReason::Cancelled;
        }
        let token = sampler.sample(&logits, &session.tokens);
        if !params.ignore_eos && model.config().eos_ids.contains(&token) {
            break FinishReason::Stop;
        }
        completion_tokens += 1;

        let (piece, stopped) = stops.push(&decoder.push(token)?);
        text.push_str(&piece);
        if on_token(&piece).is_break() {
            break FinishReason::Cancelled;
        }
        if stopped {
            stop_string_matched = true;
            break FinishReason::Stop;
        }
        // Checked here as well so the last token does not cost a forward pass
        // whose logits nobody will look at.
        if completion_tokens >= params.max_tokens || session.cache.remaining() == 0 {
            break FinishReason::Length;
        }
        logits = model.forward(backend, &[token], &mut session.cache)?;
        session.tokens.push(token);
    };
    let decode = started.elapsed();

    // Release what the decoder and the stop matcher were still holding. After a stop
    // string or a cancellation there is nothing the caller should see.
    if !stop_string_matched && finish_reason != FinishReason::Cancelled {
        let (mut tail, stopped) = stops.push(&decoder.finish()?);
        if !stopped {
            tail.push_str(&stops.finish());
        }
        if !tail.is_empty() {
            text.push_str(&tail);
            let _ = on_token(&tail);
        }
    }

    Ok(Generation {
        text,
        prompt_tokens: prompt.len(),
        cached_tokens: cached,
        completion_tokens,
        finish_reason,
        prefill,
        decode,
    })
}
