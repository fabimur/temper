//! The engine thread on the tiny chat fixture: order, cancellation, the queue
//! limit and the model's life cycle.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use temper_backend_cpu::CpuBackend;
use temper_engine::generate::{FinishReason, GenerateParams};
use temper_engine::sampler::SamplerConfig;
use temper_engine::service::{Engine, EngineConfig, Event, Prompt, Request, RequestError, Stats, SubmitError, Summary};
use temper_loader::chat::Message;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::error::TryRecvError;

fn config() -> EngineConfig {
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-chat/tiny-chat.gguf");
    EngineConfig::new(model)
}

fn engine(config: EngineConfig) -> Engine {
    Engine::spawn(config, || Ok(CpuBackend::new()))
}

fn chat(text: &str, max_tokens: usize) -> Request {
    Request {
        prompt: Prompt::Chat(vec![Message::new("user", text)]),
        params: GenerateParams {
            max_tokens,
            sampler: SamplerConfig::greedy(),
            ..GenerateParams::default()
        },
    }
}

/// Waits for a request to end and returns its text and how it ended.
fn finish(mut events: UnboundedReceiver<Event>) -> Result<(String, Summary), RequestError> {
    let mut text = String::new();
    let mut started = false;
    loop {
        match events
            .blocking_recv()
            .expect("the engine dropped a request without finishing it")
        {
            Event::Started { prompt_tokens } => {
                assert!(!started && prompt_tokens > 0);
                started = true;
            }
            Event::Text(piece) => {
                assert!(started && !piece.is_empty());
                text.push_str(&piece);
            }
            Event::Done(summary) => {
                assert!(started);
                assert!(events.blocking_recv().is_none(), "nothing comes after Done");
                return Ok((text, summary));
            }
            Event::Error(error) => return Err(error),
        }
    }
}

fn wait_for(what: &str, condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn answers_a_request_and_counts_it() {
    let engine = engine(config());
    assert_eq!(
        Stats::get(&engine.stats().loaded),
        0,
        "nothing is loaded before the first request"
    );

    let (text, summary) = finish(engine.submit(chat("hello", 12)).unwrap()).unwrap();
    assert_eq!(summary.completion_tokens, 12);
    assert_eq!(summary.finish_reason, FinishReason::Length);
    assert!(!text.is_empty());

    // Greedy sampling: the same request gives the same answer, from the cache.
    let (again, second) = finish(engine.submit(chat("hello", 12)).unwrap()).unwrap();
    assert_eq!(again, text);
    assert_eq!(second.cached_tokens, summary.prompt_tokens - 1);

    let stats = engine.stats();
    assert_eq!(Stats::get(&stats.completed), 2);
    assert_eq!(Stats::get(&stats.completion_tokens), 24);
    assert_eq!(Stats::get(&stats.prompt_tokens), 2 * summary.prompt_tokens as u64);
    assert_eq!((Stats::get(&stats.model_loads), Stats::get(&stats.loaded)), (1, 1));
    assert_eq!(Stats::get(&stats.in_flight), 0);
}

#[test]
fn a_request_is_counted_before_its_last_event_arrives() {
    let engine = engine(config());
    let stats = engine.stats();
    let empty = Request {
        prompt: Prompt::Text(String::new()),
        params: GenerateParams::default(),
    };
    for round in 1..=500 {
        for (request, counter) in [(chat("hello", 1), &stats.completed), (empty.clone(), &stats.failed)] {
            let mut events = engine.submit(request).unwrap();
            // Polled, not blocked on, to look at the counters as early as possible.
            loop {
                match events.try_recv() {
                    Ok(Event::Done(_) | Event::Error(_)) => break,
                    Ok(_) => {}
                    Err(TryRecvError::Empty) => std::hint::spin_loop(),
                    Err(TryRecvError::Disconnected) => panic!("the request never finished"),
                }
            }
            assert_eq!((Stats::get(counter), Stats::get(&stats.in_flight)), (round, 0));
        }
    }
}

#[test]
fn serves_requests_in_the_order_they_arrive() {
    let engine = engine(config());
    let requests: Vec<_> = (0..6)
        .map(|i| engine.submit(chat(&format!("number {i}"), 40)).unwrap())
        .collect();
    let mut waits = Vec::new();
    for events in requests {
        waits.push(finish(events).unwrap().1.queued);
    }
    // Each one waited for all the ones before it.
    assert!(waits.windows(2).all(|pair| pair[0] < pair[1]), "{waits:?}");
}

#[test]
fn refuses_requests_when_the_queue_is_full() {
    let engine = engine(EngineConfig {
        queue_depth: 2,
        ..config()
    });
    // Long enough that none of them finishes while the rest are submitted.
    let mut accepted = Vec::new();
    let mut refused = 0;
    for _ in 0..8 {
        match engine.submit(chat("hello", 2000)) {
            Ok(events) => accepted.push(events),
            Err(err) => {
                assert_eq!(err, SubmitError::QueueFull);
                refused += 1;
            }
        }
    }
    // One being served (if the engine already took it) and two waiting.
    assert!(
        accepted.len() == 2 || accepted.len() == 3,
        "{} accepted",
        accepted.len()
    );
    assert_eq!(Stats::get(&engine.stats().rejected), refused);

    // Giving up on all of them frees the queue again.
    drop(accepted);
    wait_for("the queue to drain", || Stats::get(&engine.stats().in_flight) == 0);
    finish(engine.submit(chat("hello", 4)).unwrap()).unwrap();
}

#[test]
fn dropping_the_receiver_cancels_generation() {
    let engine = engine(config());
    let mut events = engine.submit(chat("hello", 2000)).unwrap();
    // Wait until it is generating, then walk away.
    loop {
        if let Event::Text(_) = events.blocking_recv().unwrap() {
            break;
        }
    }
    drop(events);

    let stats = engine.stats();
    wait_for("the cancellation", || Stats::get(&stats.cancelled) == 1);
    let generated = Stats::get(&stats.completion_tokens);
    assert!(
        generated < 2000,
        "generated all {generated} tokens after the client left"
    );
    assert_eq!(Stats::get(&stats.completed), 0);

    // The engine is free for the next request.
    let (_, summary) = finish(engine.submit(chat("hello", 4)).unwrap()).unwrap();
    assert_eq!(summary.completion_tokens, 4);
}

#[test]
fn a_request_cancelled_while_queued_is_never_run() {
    let engine = engine(config());
    let first = engine.submit(chat("first", 300)).unwrap();
    let second = engine.submit(chat("second", 300)).unwrap();
    drop(second);
    let (_, summary) = finish(first).unwrap();

    let stats = engine.stats();
    wait_for("the second request to be skipped", || Stats::get(&stats.cancelled) == 1);
    // Only the first request's tokens were ever counted.
    assert_eq!(Stats::get(&stats.prompt_tokens), summary.prompt_tokens as u64);
    assert_eq!(Stats::get(&stats.completion_tokens), 300);
}

#[test]
fn reports_prompts_that_cannot_work() {
    // 16 KiB of cache: 2 layers x 2 x 32 values x 4 bytes is 512 bytes a token, so 32 tokens.
    let engine = engine(EngineConfig {
        kv_memory: 16 << 10,
        ..config()
    });
    let long = "word ".repeat(100);
    let error = finish(engine.submit(chat(&long, 4)).unwrap()).unwrap_err();
    assert!(
        matches!(&error, RequestError::Invalid(message) if message.contains("context holds 32")),
        "{error:?}"
    );

    let empty = Request {
        prompt: Prompt::Text(String::new()),
        params: GenerateParams::default(),
    };
    let error = finish(engine.submit(empty).unwrap()).unwrap_err();
    assert!(matches!(error, RequestError::Invalid(_)), "{error:?}");

    // Bad requests do not break the engine, and a context that fills up ends the answer.
    let (_, summary) = finish(engine.submit(chat("hi", 1000)).unwrap()).unwrap();
    assert_eq!(summary.finish_reason, FinishReason::Length);
    // The last token is sampled but never has to enter the cache.
    assert_eq!(summary.prompt_tokens + summary.completion_tokens, 33);
    assert_eq!(Stats::get(&engine.stats().failed), 2);
}

#[test]
fn a_model_that_does_not_load_is_unavailable() {
    let engine = engine(EngineConfig {
        preload: true,
        ..EngineConfig::new("/nonexistent/model.gguf")
    });
    for _ in 0..2 {
        let error = finish(engine.submit(chat("hello", 4)).unwrap()).unwrap_err();
        assert!(
            matches!(&error, RequestError::Unavailable(message) if message.contains("model.gguf")),
            "{error:?}"
        );
    }

    let engine = Engine::spawn::<CpuBackend, _>(config(), || Err("no GPU here".to_owned()));
    let error = finish(engine.submit(chat("hello", 4)).unwrap()).unwrap_err();
    assert_eq!(error, RequestError::Unavailable("no GPU here".to_owned()));
}

#[test]
fn preloads_and_unloads_when_idle() {
    let engine = engine(EngineConfig {
        preload: true,
        idle_unload: Some(Duration::from_millis(40)),
        ..config()
    });
    let stats = engine.stats();
    wait_for("the preload", || Stats::get(&stats.loaded) == 1);
    wait_for("the idle unload", || Stats::get(&stats.loaded) == 0);

    // The next request brings it back, and it works like before.
    let (text, _) = finish(engine.submit(chat("hello", 8)).unwrap()).unwrap();
    assert_eq!(Stats::get(&stats.model_loads), 2);
    wait_for("the second unload", || Stats::get(&stats.loaded) == 0);
    let (again, summary) = finish(engine.submit(chat("hello", 8)).unwrap()).unwrap();
    assert_eq!(again, text);
    assert_eq!(summary.cached_tokens, 0, "a reloaded model starts with an empty cache");
}
