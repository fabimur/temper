//! `temper run`: chat with a model in the terminal.

use std::io::{self, BufRead, IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use temper_backend_cpu::CpuBackend;
use temper_core::Backend;
use temper_engine::generate::{GenerateParams, Generation, Session, generate, kv_capacity};
use temper_engine::runtime::LoadedModel;
use temper_engine::sampler::SamplerConfig;
use temper_loader::chat::Message;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BackendKind {
    /// Reference implementation, runs anywhere
    Cpu,
    /// The GPU, on Apple Silicon
    Metal,
}

const DEFAULT_BACKEND: &str = if cfg!(target_os = "macos") { "metal" } else { "cpu" };

#[derive(clap::Args)]
pub struct Args {
    /// Path to a .gguf model
    model: PathBuf,

    /// What runs the model
    #[arg(short, long, value_enum, default_value = DEFAULT_BACKEND)]
    backend: BackendKind,

    /// tokenizer.json to use [default: the one next to the model]
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Answer this one message and exit instead of starting a chat
    #[arg(short, long)]
    prompt: Option<String>,

    /// System prompt
    #[arg(short, long)]
    system: Option<String>,

    /// Memory for the key/value cache, in MiB. Decides how long a conversation can get
    #[arg(long, default_value_t = 512)]
    kv_memory: u64,

    /// Most tokens to generate per reply
    #[arg(short = 'n', long, default_value_t = 512)]
    max_tokens: usize,

    /// 0 always picks the most likely token
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,

    /// Sample from the k most likely tokens (0 = off)
    #[arg(long, default_value_t = 40)]
    top_k: usize,

    /// Sample from the smallest set of tokens with this much probability (1 = off)
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,

    /// Drop tokens less likely than this fraction of the best one (0 = off)
    #[arg(long, default_value_t = 0.05)]
    min_p: f32,

    /// Penalize tokens that were used recently (1 = off)
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,

    /// Seed for sampling [default: random]
    #[arg(long)]
    seed: Option<u64>,
}

impl Args {
    fn params(&self) -> GenerateParams {
        GenerateParams {
            max_tokens: self.max_tokens,
            sampler: SamplerConfig {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                min_p: self.min_p,
                repetition_penalty: self.repeat_penalty,
                seed: self.seed,
                ..SamplerConfig::default()
            },
            stop: Vec::new(),
            ..GenerateParams::default()
        }
    }
}

pub fn run(args: &Args) -> Result<()> {
    match args.backend {
        BackendKind::Cpu => chat(&CpuBackend::new(), args),
        BackendKind::Metal => run_on_metal(args),
    }
}

#[cfg(target_os = "macos")]
fn run_on_metal(args: &Args) -> Result<()> {
    let backend = temper_backend_metal::MetalBackend::new().context("could not start the Metal backend")?;
    chat(&backend, args)
}

#[cfg(not(target_os = "macos"))]
fn run_on_metal(_: &Args) -> Result<()> {
    bail!("the Metal backend only exists on macOS, use --backend cpu")
}

fn chat<B: Backend>(backend: &B, args: &Args) -> Result<()> {
    let started = Instant::now();
    let loaded = LoadedModel::load(backend, &args.model, args.tokenizer.as_deref())
        .with_context(|| format!("failed to load {}", args.model.display()))?;
    let config = loaded.model.config();

    let capacity = kv_capacity(config, args.kv_memory * 1024 * 1024, backend.activation_dtype());
    if capacity < 2 {
        bail!(
            "--kv-memory {} is too small to hold any context for this model",
            args.kv_memory
        );
    }
    let mut session = Session::new(&loaded.model, backend, capacity)?;
    eprintln!(
        "{} on {}: {} layers, context {capacity} tokens, loaded in {:.2}s",
        loaded.name,
        backend.name(),
        config.n_layers,
        started.elapsed().as_secs_f32()
    );

    let mut messages = Vec::new();
    if let Some(system) = &args.system {
        messages.push(Message::new("system", system));
    }
    let params = args.params();

    if let Some(prompt) = &args.prompt {
        messages.push(Message::new("user", prompt));
        reply(backend, &loaded, &mut session, &messages, &params)?;
        return Ok(());
    }

    let interactive = io::stdin().is_terminal();
    if interactive {
        eprintln!("/clear starts a new conversation, /exit or ctrl-d quits\n");
    }
    let mut lines = io::stdin().lock().lines();
    loop {
        if interactive {
            eprint!(">>> ");
            io::stderr().flush()?;
        }
        let Some(line) = lines.next() else {
            break;
        };
        let line = line?;
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/clear" => {
                messages.truncate(usize::from(args.system.is_some()));
                session.clear();
                continue;
            }
            text => messages.push(Message::new("user", text)),
        }
        match reply(backend, &loaded, &mut session, &messages, &params) {
            Ok(generation) => messages.push(Message::new("assistant", generation.text.trim())),
            Err(err) => {
                // Most likely the conversation outgrew the context. Drop the message
                // that did not fit and let the user decide what to do.
                eprintln!("error: {err:#}");
                messages.pop();
            }
        }
    }
    Ok(())
}

/// Generates the assistant's next message, streaming it to stdout.
fn reply<B: Backend>(
    backend: &B,
    loaded: &LoadedModel<B>,
    session: &mut Session<B>,
    messages: &[Message],
    params: &GenerateParams,
) -> Result<Generation> {
    let prompt = loaded.chat_prompt(messages)?;
    let mut stdout = io::stdout().lock();
    let generation = generate(
        &loaded.model,
        backend,
        loaded.tokenizer.clone(),
        session,
        &prompt,
        params,
        |piece| {
            // A closed pipe is a reason to stop generating, not to crash.
            match stdout.write_all(piece.as_bytes()).and_then(|()| stdout.flush()) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        },
    )?;
    let _ = writeln!(stdout);
    drop(stdout);

    let per_second = |tokens: usize, seconds: f32| if seconds > 0.0 { tokens as f32 / seconds } else { 0.0 };
    let fresh = generation.prompt_tokens - generation.cached_tokens;
    eprintln!(
        "[prompt {} tokens ({} cached) at {:.1} tok/s, generated {} at {:.1} tok/s, {}]",
        generation.prompt_tokens,
        generation.cached_tokens,
        per_second(fresh, generation.prefill.as_secs_f32()),
        generation.completion_tokens,
        per_second(generation.completion_tokens, generation.decode.as_secs_f32()),
        generation.finish_reason.as_str(),
    );
    Ok(generation)
}
