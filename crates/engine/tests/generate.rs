//! The generation loop on the tiny fixture model. Its output is noise, but noise
//! that has to be reproducible, respect every stop condition and reuse the cache.

use std::ops::ControlFlow;
use std::path::PathBuf;

use temper_backend_cpu::CpuBackend;
use temper_core::DType;
use temper_engine::error::EngineError;
use temper_engine::generate::{
    FinishReason, GenerateParams, Generation, Session, generate, generate_until, kv_capacity,
};
use temper_engine::sampler::SamplerConfig;
use temper_loader::gguf::GgufFile;
use temper_loader::tokenizer::Tokenizer;
use temper_models::Llama;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

struct Fixture {
    model: Llama<CpuBackend>,
    // The tiny tokenizer has more tokens than the tiny model, which is fine: the
    // model only ever produces ids below 256 and those are all valid.
    tokenizer: Tokenizer,
}

fn load() -> Fixture {
    let file = GgufFile::open(fixture("tiny-llama.gguf")).unwrap();
    Fixture {
        model: Llama::load(&CpuBackend::new(), &file).unwrap(),
        tokenizer: Tokenizer::from_file(fixture("tiny-tokenizer.json")).unwrap(),
    }
}

const PROMPT: [u32; 6] = [72, 101, 108, 108, 111, 33];

fn seeded(seed: u64, max_tokens: usize) -> GenerateParams {
    let sampler = SamplerConfig {
        seed: Some(seed),
        temperature: 1.0,
        ..SamplerConfig::default()
    };
    GenerateParams {
        max_tokens,
        sampler,
        stop: Vec::new(),
        ..GenerateParams::default()
    }
}

fn run(f: &Fixture, session: &mut Session<CpuBackend>, prompt: &[u32], params: &GenerateParams) -> Generation {
    generate(
        &f.model,
        &CpuBackend::new(),
        f.tokenizer.clone(),
        session,
        prompt,
        params,
        |_| ControlFlow::Continue(()),
    )
    .unwrap()
}

#[test]
fn stops_at_max_tokens_and_reports_usage() {
    let f = load();
    let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
    let out = run(&f, &mut session, &PROMPT, &seeded(1, 10));
    assert_eq!(out.finish_reason, FinishReason::Length);
    assert_eq!(
        (out.prompt_tokens, out.cached_tokens, out.completion_tokens),
        (6, 0, 10)
    );
    // The last sampled token is returned but not fed back, so it is not in the cache.
    assert_eq!(session.tokens().len(), 6 + 9);
    assert_eq!(&session.tokens()[..6], PROMPT);
}

#[test]
fn the_seed_decides_the_output() {
    let f = load();
    let text = |seed| {
        run(
            &f,
            &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
            &PROMPT,
            &seeded(seed, 24),
        )
        .text
    };
    assert_eq!(text(7), text(7));
    assert_ne!(text(7), text(8));

    let greedy = GenerateParams {
        max_tokens: 24,
        sampler: SamplerConfig::greedy(),
        stop: Vec::new(),
        ..GenerateParams::default()
    };
    let a = run(
        &f,
        &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
        &PROMPT,
        &greedy,
    )
    .text;
    let b = run(
        &f,
        &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
        &PROMPT,
        &greedy,
    )
    .text;
    assert_eq!(a, b);
}

#[test]
fn streamed_pieces_add_up_to_the_text() {
    let f = load();
    let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
    let mut streamed = String::new();
    let out = generate(
        &f.model,
        &CpuBackend::new(),
        f.tokenizer.clone(),
        &mut session,
        &PROMPT,
        &seeded(3, 32),
        |piece| {
            streamed.push_str(piece);
            ControlFlow::Continue(())
        },
    )
    .unwrap();
    assert_eq!(streamed, out.text);
    assert!(!out.text.is_empty());
}

#[test]
fn a_stop_string_ends_generation_and_is_not_returned() {
    let f = load();
    let full = run(
        &f,
        &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
        &PROMPT,
        &seeded(5, 32),
    )
    .text;
    // Stop on something from the middle of what this seed generates.
    let chars: Vec<char> = full.chars().collect();
    assert!(chars.len() > 8, "{full:?}");
    let stop: String = chars[chars.len() / 2..chars.len() / 2 + 2].iter().collect();
    let expected = &full[..full.find(&stop).unwrap()];

    let params = GenerateParams {
        stop: vec![stop.clone()],
        ..seeded(5, 32)
    };
    let out = run(
        &f,
        &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
        &PROMPT,
        &params,
    );
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.text, expected);
    assert!(out.completion_tokens < 32);
}

#[test]
fn the_callback_can_cancel() {
    let f = load();
    let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
    let mut calls = 0;
    let out = generate(
        &f.model,
        &CpuBackend::new(),
        f.tokenizer.clone(),
        &mut session,
        &PROMPT,
        &seeded(1, 32),
        |_| {
            calls += 1;
            if calls == 4 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    )
    .unwrap();
    assert_eq!(out.finish_reason, FinishReason::Cancelled);
    assert_eq!((calls, out.completion_tokens), (4, 4));
}

#[test]
fn a_session_reuses_the_shared_prefix() {
    let f = load();
    let params = GenerateParams {
        max_tokens: 8,
        sampler: SamplerConfig::greedy(),
        stop: Vec::new(),
        ..GenerateParams::default()
    };
    let longer: Vec<u32> = PROMPT.iter().copied().chain([32, 87, 104, 121]).collect();
    let fresh = run(
        &f,
        &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
        &longer,
        &params,
    );

    // Same session: first the short prompt, then one that extends it.
    let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
    run(&f, &mut session, &PROMPT, &params);
    let reused = run(&f, &mut session, &longer, &params);
    assert_eq!(reused.cached_tokens, 6);
    assert_eq!(reused.text, fresh.text);

    // Repeating a prompt exactly still has to run its last token.
    let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
    let first = run(&f, &mut session, &PROMPT, &params);
    let again = run(&f, &mut session, &PROMPT, &params);
    assert_eq!(again.cached_tokens, 5);
    assert_eq!(again.text, first.text);

    // A different prompt throws the cache away.
    let other = run(&f, &mut session, &[1, 2, 3], &params);
    assert_eq!(other.cached_tokens, 0);
}

#[test]
fn generation_stops_when_the_context_is_full() {
    let f = load();
    let mut session = Session::new(&f.model, &CpuBackend::new(), 10).unwrap();
    let out = run(&f, &mut session, &PROMPT, &seeded(1, 100));
    assert_eq!(out.finish_reason, FinishReason::Length);
    // 6 prompt tokens leave room for 4 more in the cache, plus the one sampled last.
    assert_eq!(out.completion_tokens, 5);
    assert_eq!(session.tokens().len(), 10);
}

#[test]
fn prompts_that_cannot_run_are_rejected() {
    let f = load();
    let mut session = Session::new(&f.model, &CpuBackend::new(), 6).unwrap();
    let go = |session: &mut Session<CpuBackend>, prompt: &[u32]| {
        generate(
            &f.model,
            &CpuBackend::new(),
            f.tokenizer.clone(),
            session,
            prompt,
            &seeded(1, 4),
            |_| ControlFlow::Continue(()),
        )
    };
    assert!(matches!(go(&mut session, &[]), Err(EngineError::EmptyPrompt)));
    assert!(matches!(
        go(&mut session, &PROMPT),
        Err(EngineError::PromptTooLong { tokens: 6, capacity: 6 })
    ));
    assert!(go(&mut session, &PROMPT[..5]).is_ok());
}

#[test]
fn kv_capacity_follows_the_budget() {
    let f = load();
    let config = f.model.config();
    // 2 layers, keys and values, 32 values per token.
    let per_token_f32 = 2 * 2 * 32 * 4;
    assert_eq!(kv_capacity(config, 10 * per_token_f32, DType::F32), 10);
    assert_eq!(kv_capacity(config, 10 * per_token_f32, DType::F16), 20);
    assert_eq!(kv_capacity(config, 10 * per_token_f32 - 1, DType::F32), 9);
    // Never more than the model was trained for.
    assert_eq!(kv_capacity(config, u64::MAX, DType::F32), config.context_length);
    assert_eq!(kv_capacity(config, 0, DType::F32), 0);
}

#[test]
fn a_prompt_fed_in_pieces_gives_the_same_output() {
    let f = load();
    let prompt: Vec<u32> = (0..23).map(|i| (i * 11 + 3) % 256).collect();
    let run_with = |prefill_chunk| {
        let params = GenerateParams {
            prefill_chunk,
            ..seeded(9, 12)
        };
        let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
        let out = run(&f, &mut session, &prompt, &params);
        (out.text, session.tokens().to_vec())
    };
    let whole = run_with(512);
    for chunk in [1, 5, 23, 0] {
        assert_eq!(run_with(chunk), whole, "chunks of {chunk}");
    }
}

#[test]
fn perplexity_of_a_random_model_is_about_the_vocabulary_size() {
    use temper_engine::perplexity::perplexity;

    let f = load();
    let tokens: Vec<u32> = (0..70).map(|i| (i * 37 + 11) % 256).collect();
    let mut calls = 0;
    let result = perplexity(&f.model, &CpuBackend::new(), &tokens, 16, None, |_, _| calls += 1).unwrap();
    // 70 tokens are 4 whole windows of 16; each scores positions 8..15.
    assert_eq!((result.windows, result.tokens, calls), (4, 28, 4));
    // An untrained model knows nothing: it is as lost as a uniform guess, give or take.
    assert!(
        result.perplexity > 50.0 && result.perplexity < 5000.0,
        "{}",
        result.perplexity
    );

    let limited = perplexity(&f.model, &CpuBackend::new(), &tokens, 16, Some(2), |_, _| {}).unwrap();
    assert_eq!((limited.windows, limited.tokens), (2, 14));
    assert!(perplexity(&f.model, &CpuBackend::new(), &tokens[..10], 16, None, |_, _| {}).is_err());
}

#[test]
fn a_cancelled_prompt_stops_between_chunks_and_keeps_what_it_processed() {
    use std::cell::Cell;

    let f = load();
    let mut session = Session::new(&f.model, &CpuBackend::new(), 64).unwrap();
    let prompt: Vec<u32> = (0..40).collect();
    let params = GenerateParams {
        prefill_chunk: 16,
        ..seeded(1, 8)
    };

    // Lets two chunks through and gives up before the third.
    let asked = Cell::new(0);
    let cancelled = || {
        asked.set(asked.get() + 1);
        asked.get() > 2
    };
    let tokenizer = f.tokenizer.clone();
    let no_tokens = |_: &str| -> ControlFlow<()> { panic!("no token should be generated") };
    let out = generate_until(
        &f.model,
        &CpuBackend::new(),
        tokenizer,
        &mut session,
        &prompt,
        &params,
        &cancelled,
        no_tokens,
    )
    .unwrap();
    assert_eq!(out.finish_reason, FinishReason::Cancelled);
    assert_eq!((out.completion_tokens, out.text.as_str()), (0, ""));
    assert_eq!(session.tokens(), &prompt[..32]);

    // The same prompt again only has to run what was left.
    let out = run(&f, &mut session, &prompt, &params);
    assert_eq!(out.cached_tokens, 32);
    let fresh = run(
        &f,
        &mut Session::new(&f.model, &CpuBackend::new(), 64).unwrap(),
        &prompt,
        &params,
    );
    assert_eq!(out.text, fresh.text);
}
