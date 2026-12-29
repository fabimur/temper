//! The engine thread: one model, one request at a time, in the order they came.
//!
//! Whoever serves requests talks to an [`Engine`] handle, which can be cloned and
//! sent anywhere. The model and its backend live on a thread of their own and never
//! leave it: the Metal backend is not `Send`, and generation is blocking work that
//! does not belong on an async runtime anyway.
//!
//! A request is answered through a channel of [`Event`]s. Dropping the receiving end
//! is how a request is cancelled, whether it is still queued or already generating.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use temper_core::Backend;
use temper_loader::chat::Message;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::error::EngineError;
use crate::generate::{FinishReason, GenerateParams, Session, generate_until, kv_capacity};
use crate::runtime::LoadedModel;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model: PathBuf,
    /// tokenizer.json to use instead of the one next to the model.
    pub tokenizer: Option<PathBuf>,
    /// Memory for the key/value cache, in bytes. Decides how long a context fits.
    pub kv_memory: u64,
    /// Requests that may wait behind the one being served. One more is refused.
    pub queue_depth: usize,
    /// Load the model when the engine starts instead of on the first request.
    pub preload: bool,
    /// Free the model after this long without requests. It is loaded again when
    /// the next one arrives.
    pub idle_unload: Option<Duration>,
}

impl EngineConfig {
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            tokenizer: None,
            kv_memory: 512 << 20,
            queue_depth: 16,
            preload: false,
            idle_unload: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Prompt {
    /// A conversation, to be laid out with the model's chat template.
    Chat(Vec<Message>),
    /// Text to continue as it is.
    Text(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub prompt: Prompt,
    pub params: GenerateParams,
}

/// What a request sends back, in this order: `Started`, any number of `Text`, then
/// `Done`. An `Error` can take the place of any of them and is always the last event.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The request reached the front of the queue and its prompt is acceptable.
    Started {
        prompt_tokens: usize,
    },
    Text(String),
    Done(Summary),
    Error(RequestError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
    /// Time spent waiting for earlier requests.
    pub queued: Duration,
    pub prefill: Duration,
    pub decode: Duration,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RequestError {
    /// The request can never work: an empty prompt, one longer than the context,
    /// messages the chat template refuses.
    #[error("{0}")]
    Invalid(String),
    /// The model could not be loaded.
    #[error("{0}")]
    Unavailable(String),
    /// Something broke while generating.
    #[error("{0}")]
    Internal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    #[error("too many requests are waiting already")]
    QueueFull,
    #[error("the engine has stopped")]
    Stopped,
}

/// Counters for the metrics endpoint. All of them only ever grow, except the two
/// gauges at the end.
#[derive(Debug, Default)]
pub struct Stats {
    pub completed: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    pub rejected: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub queued_micros: AtomicU64,
    pub prefill_micros: AtomicU64,
    pub decode_micros: AtomicU64,
    pub model_loads: AtomicU64,
    pub load_micros: AtomicU64,
    /// Requests waiting or being served right now.
    pub in_flight: AtomicU64,
    /// 1 while the model is in memory.
    pub loaded: AtomicU64,
}

impl Stats {
    fn add(counter: &AtomicU64, value: u64) {
        counter.fetch_add(value, Ordering::Relaxed);
    }

    pub fn get(counter: &AtomicU64) -> u64 {
        counter.load(Ordering::Relaxed)
    }
}

struct Job {
    request: Request,
    events: UnboundedSender<Event>,
    submitted: Instant,
}

/// A handle to the engine thread. The thread stops when the last handle is dropped.
#[derive(Clone)]
pub struct Engine {
    queue: SyncSender<Job>,
    stats: Arc<Stats>,
}

impl Engine {
    /// Starts the engine thread. `backend` is called on that thread, once for each
    /// time the model is loaded.
    pub fn spawn<B, F>(config: EngineConfig, backend: F) -> Self
    where
        B: Backend + 'static,
        F: Fn() -> Result<B, String> + Send + 'static,
    {
        // The request being served has left the queue, so this many can wait.
        let (queue, jobs) = mpsc::sync_channel::<Job>(config.queue_depth);
        let stats = Arc::new(Stats::default());
        let shared = stats.clone();
        std::thread::Builder::new()
            .name("temper-engine".to_owned())
            // The worker is put together on its thread because a loaded model
            // cannot cross threads.
            .spawn(move || {
                Worker {
                    config,
                    backend,
                    stats: shared,
                    state: None,
                }
                .run(&jobs)
            })
            .expect("failed to start the engine thread");
        Self { queue, stats }
    }

    /// Queues a request. Its events arrive on the returned channel; dropping the
    /// channel cancels the request.
    pub fn submit(&self, request: Request) -> Result<UnboundedReceiver<Event>, SubmitError> {
        let (events, receiver) = unbounded_channel();
        let job = Job {
            request,
            events,
            submitted: Instant::now(),
        };
        // Counted before it is queued so the engine thread cannot finish the
        // request before it was counted.
        Stats::add(&self.stats.in_flight, 1);
        match self.queue.try_send(job) {
            Ok(()) => Ok(receiver),
            Err(err) => {
                self.stats.in_flight.fetch_sub(1, Ordering::Relaxed);
                Err(match err {
                    TrySendError::Full(_) => {
                        Stats::add(&self.stats.rejected, 1);
                        SubmitError::QueueFull
                    }
                    TrySendError::Disconnected(_) => SubmitError::Stopped,
                })
            }
        }
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }
}

/// How a request ended, with what its last event has to say.
enum Outcome {
    Completed(Summary),
    Cancelled,
    Failed(RequestError),
}

/// A loaded model. The fields are dropped in this order, the backend last.
struct State<B: Backend> {
    session: Session<B>,
    loaded: LoadedModel<B>,
    backend: B,
}

struct Worker<B: Backend, F> {
    config: EngineConfig,
    backend: F,
    stats: Arc<Stats>,
    state: Option<State<B>>,
}

impl<B: Backend, F: Fn() -> Result<B, String>> Worker<B, F> {
    fn run(mut self, jobs: &mpsc::Receiver<Job>) {
        if self.config.preload {
            // A failure here is reported to the first request, which tries again.
            let _ = self.load();
        }
        loop {
            let job = match (self.config.idle_unload, &self.state) {
                (Some(idle), Some(_)) => match jobs.recv_timeout(idle) {
                    Ok(job) => job,
                    Err(RecvTimeoutError::Timeout) => {
                        self.unload();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                _ => match jobs.recv() {
                    Ok(job) => job,
                    Err(_) => return,
                },
            };
            let outcome = self.serve(&job);
            let (counter, last) = match outcome {
                Outcome::Completed(summary) => (&self.stats.completed, Some(Event::Done(summary))),
                Outcome::Cancelled => (&self.stats.cancelled, None),
                Outcome::Failed(error) => (&self.stats.failed, Some(Event::Error(error))),
            };
            // Counted before the last event is sent, so whoever receives it already
            // finds the request in the metrics.
            Stats::add(counter, 1);
            self.stats.in_flight.fetch_sub(1, Ordering::Relaxed);
            if let Some(event) = last {
                let _ = job.events.send(event);
            }
        }
    }

    fn load(&mut self) -> Result<(), String> {
        if self.state.is_some() {
            return Ok(());
        }
        let started = Instant::now();
        let backend = (self.backend)()?;
        let loaded = LoadedModel::load(&backend, &self.config.model, self.config.tokenizer.as_deref())
            .map_err(|err| format!("failed to load {}: {err}", self.config.model.display()))?;
        let capacity = kv_capacity(loaded.model.config(), self.config.kv_memory, backend.activation_dtype());
        if capacity < 2 {
            return Err(format!(
                "{} bytes of key/value cache do not hold a single token",
                self.config.kv_memory
            ));
        }
        let session = Session::new(&loaded.model, &backend, capacity).map_err(|err| err.to_string())?;
        self.state = Some(State {
            session,
            loaded,
            backend,
        });
        Stats::add(&self.stats.model_loads, 1);
        Stats::add(&self.stats.load_micros, started.elapsed().as_micros() as u64);
        self.stats.loaded.store(1, Ordering::Relaxed);
        Ok(())
    }

    fn unload(&mut self) {
        self.state = None;
        self.stats.loaded.store(0, Ordering::Relaxed);
    }

    fn serve(&mut self, job: &Job) -> Outcome {
        let stats = self.stats.clone();
        // Nobody is waiting for the answer any more.
        if job.events.is_closed() {
            return Outcome::Cancelled;
        }
        let queued = job.submitted.elapsed();
        if let Err(message) = self.load() {
            return Outcome::Failed(RequestError::Unavailable(message));
        }
        let state = self.state.as_mut().expect("the model was just loaded");

        let tokens = match &job.request.prompt {
            Prompt::Chat(messages) => state.loaded.chat_prompt(messages),
            Prompt::Text(text) => state.loaded.text_prompt(text),
        };
        let tokens = match tokens {
            Ok(tokens) if tokens.is_empty() => return Outcome::Failed(invalid(&EngineError::EmptyPrompt)),
            Ok(tokens) if tokens.len() >= state.session.capacity() => {
                let capacity = state.session.capacity();
                return Outcome::Failed(invalid(&EngineError::PromptTooLong {
                    tokens: tokens.len(),
                    capacity,
                }));
            }
            Ok(tokens) => tokens,
            Err(err) => return Outcome::Failed(invalid(&err)),
        };
        if job
            .events
            .send(Event::Started {
                prompt_tokens: tokens.len(),
            })
            .is_err()
        {
            return Outcome::Cancelled;
        }

        let result = generate_until(
            &state.loaded.model,
            &state.backend,
            state.loaded.tokenizer.clone(),
            &mut state.session,
            &tokens,
            &job.request.params,
            &|| job.events.is_closed(),
            |piece| {
                // Most tokens complete no text; there is nothing to send for those.
                if !piece.is_empty() && job.events.send(Event::Text(piece.to_owned())).is_err() {
                    return std::ops::ControlFlow::Break(());
                }
                std::ops::ControlFlow::Continue(())
            },
        );
        let generation = match result {
            Ok(generation) => generation,
            Err(err) => {
                // The cache may be half written; do not let the next request reuse it.
                state.session.clear();
                return Outcome::Failed(RequestError::Internal(err.to_string()));
            }
        };

        Stats::add(&stats.prompt_tokens, generation.prompt_tokens as u64);
        Stats::add(&stats.cached_tokens, generation.cached_tokens as u64);
        Stats::add(&stats.completion_tokens, generation.completion_tokens as u64);
        Stats::add(&stats.queued_micros, queued.as_micros() as u64);
        Stats::add(&stats.prefill_micros, generation.prefill.as_micros() as u64);
        Stats::add(&stats.decode_micros, generation.decode.as_micros() as u64);

        if generation.finish_reason == FinishReason::Cancelled || job.events.is_closed() {
            return Outcome::Cancelled;
        }
        Outcome::Completed(Summary {
            prompt_tokens: generation.prompt_tokens,
            cached_tokens: generation.cached_tokens,
            completion_tokens: generation.completion_tokens,
            finish_reason: generation.finish_reason,
            queued,
            prefill: generation.prefill,
            decode: generation.decode,
        })
    }
}

fn invalid(error: &EngineError) -> RequestError {
    RequestError::Invalid(error.to_string())
}
