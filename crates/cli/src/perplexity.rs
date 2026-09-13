//! `temper perplexity`: how well a model predicts a text.

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use temper_core::Backend;
use temper_engine::perplexity::perplexity;
use temper_engine::runtime::LoadedModel;

use crate::backend::{BackendKind, DEFAULT_BACKEND, with_backend};

#[derive(clap::Args)]
pub struct Args {
    /// Path to a .gguf model
    model: PathBuf,

    /// Text file to score
    text: PathBuf,

    /// What runs the model
    #[arg(short, long, value_enum, default_value = DEFAULT_BACKEND)]
    backend: BackendKind,

    /// tokenizer.json to use [default: the one next to the model]
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Tokens per window. Only the second half of each window is scored
    #[arg(short, long, default_value_t = 512)]
    context: usize,

    /// Stop after this many windows [default: the whole text]
    #[arg(long)]
    chunks: Option<usize>,
}

pub fn run(args: &Args) -> Result<()> {
    with_backend!(args.backend, score, args)
}

fn score<B: Backend>(backend: &B, args: &Args) -> Result<()> {
    let loaded = LoadedModel::load(backend, &args.model, args.tokenizer.as_deref())
        .with_context(|| format!("failed to load {}", args.model.display()))?;
    let text =
        std::fs::read_to_string(&args.text).with_context(|| format!("failed to read {}", args.text.display()))?;
    let tokens = loaded.text_prompt(&text)?;
    if tokens.len() < args.context {
        bail!(
            "the text is {} tokens, shorter than one window of {}",
            tokens.len(),
            args.context
        );
    }
    let windows = (tokens.len() / args.context).min(args.chunks.unwrap_or(usize::MAX));
    eprintln!(
        "{} on {}: {} tokens, {windows} windows of {}",
        loaded.name,
        backend.name(),
        tokens.len(),
        args.context
    );

    let started = Instant::now();
    let result = perplexity(
        &loaded.model,
        backend,
        &tokens,
        args.context,
        args.chunks,
        |done, running| {
            eprint!("\r[{done}/{windows}] {running:.4}");
            let _ = io::stderr().flush();
        },
    )?;
    eprintln!();
    println!(
        "perplexity {:.4} over {} tokens in {:.1}s",
        result.perplexity,
        result.tokens,
        started.elapsed().as_secs_f32()
    );
    Ok(())
}
