//! `temper bench`: time to first token and tokens per second on fixed prompts,
//! as JSON.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use temper_core::Backend;
use temper_engine::generate::{GenerateParams, Session, generate, kv_capacity};
use temper_engine::runtime::LoadedModel;
use temper_engine::sampler::SamplerConfig;
use temper_loader::chat::Message;

use crate::backend::{BackendKind, DEFAULT_BACKEND, with_backend};
use crate::cache;

#[derive(clap::Args)]
pub struct Args {
    /// A .gguf file, or a model fetched with `temper pull`
    model: String,

    /// What runs the model
    #[arg(short, long, value_enum, default_value = DEFAULT_BACKEND)]
    backend: BackendKind,

    /// tokenizer.json to use [default: the one next to the model]
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// The prompts to time and how much to generate for each
    #[arg(long, default_value = "bench/cases.toml")]
    cases: PathBuf,

    /// Timed runs of each case
    #[arg(short, long, default_value_t = 5)]
    runs: usize,

    /// Runs of each case before the timed ones
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Memory for the key/value cache, in MiB
    #[arg(long, default_value_t = 1024)]
    kv_memory: u64,

    /// Write the JSON here instead of printing it
    #[arg(short, long)]
    output: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseFile {
    case: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    /// File with the user message, relative to the file listing the cases.
    prompt: PathBuf,
    /// Exactly this many tokens are generated, whatever the model would rather do.
    max_tokens: usize,
}

#[derive(Serialize)]
struct Report {
    temper: &'static str,
    model: String,
    file: String,
    file_bytes: u64,
    backend: String,
    system: System,
    warmup: usize,
    runs: usize,
    cases: Vec<CaseReport>,
}

#[derive(Serialize)]
struct System {
    chip: Option<String>,
    memory_gb: Option<u64>,
    os: Option<String>,
}

#[derive(Serialize)]
struct CaseReport {
    name: String,
    prompt_tokens: usize,
    generated_tokens: usize,
    /// From the request to the first token, in milliseconds.
    ttft_ms: Spread,
    prompt_tokens_per_second: Spread,
    generation_tokens_per_second: Spread,
}

/// A measurement over the timed runs.
#[derive(Debug, PartialEq, Serialize)]
struct Spread {
    median: f64,
    min: f64,
    max: f64,
}

impl Spread {
    fn of(values: &[f64]) -> Self {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        let median = if sorted.len() % 2 == 1 {
            sorted[middle]
        } else {
            (sorted[middle - 1] + sorted[middle]) / 2.0
        };
        let round = |value: f64| (value * 100.0).round() / 100.0;
        Self {
            median: round(median),
            min: round(sorted[0]),
            max: round(sorted[sorted.len() - 1]),
        }
    }
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    (output.status.success() && !text.trim().is_empty()).then(|| text.trim().to_owned())
}

impl System {
    fn detect() -> Self {
        if cfg!(target_os = "macos") {
            let memory = command_output("sysctl", &["-n", "hw.memsize"]).and_then(|bytes| bytes.parse::<u64>().ok());
            Self {
                chip: command_output("sysctl", &["-n", "machdep.cpu.brand_string"]),
                memory_gb: memory.map(|bytes| bytes >> 30),
                os: command_output("sw_vers", &["-productVersion"]).map(|version| format!("macOS {version}")),
            }
        } else {
            Self {
                chip: None,
                memory_gb: None,
                os: command_output("uname", &["-sr"]),
            }
        }
    }
}

pub fn run(args: &Args) -> Result<()> {
    if args.runs == 0 {
        bail!("--runs must be at least 1");
    }
    let model = cache::resolve_model(&args.model)?;
    let text =
        std::fs::read_to_string(&args.cases).with_context(|| format!("failed to read {}", args.cases.display()))?;
    let cases: CaseFile =
        toml::from_str(&text).with_context(|| format!("invalid cases in {}", args.cases.display()))?;
    let directory = args.cases.parent().unwrap_or(Path::new("."));
    let mut prompts = Vec::new();
    for case in &cases.case {
        let path = directory.join(&case.prompt);
        let prompt = std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
        prompts.push(prompt.trim().to_owned());
    }

    let report = with_backend!(args.backend, measure, args, &model, &cases.case, &prompts)?;
    let json = serde_json::to_string_pretty(&report)?;
    match &args.output {
        Some(path) => std::fs::write(path, json + "\n").with_context(|| format!("failed to write {}", path.display())),
        None => {
            println!("{json}");
            Ok(())
        }
    }
}

fn measure<B: Backend>(backend: &B, args: &Args, model: &Path, cases: &[Case], prompts: &[String]) -> Result<Report> {
    let loaded = LoadedModel::load(backend, model, args.tokenizer.as_deref())
        .with_context(|| format!("failed to load {}", model.display()))?;
    let capacity = kv_capacity(loaded.model.config(), args.kv_memory << 20, backend.activation_dtype());
    let mut session = Session::new(&loaded.model, backend, capacity.max(2))?;
    eprintln!("{} on {}, context {capacity} tokens", loaded.name, backend.name());

    let mut reports = Vec::new();
    for (case, prompt) in cases.iter().zip(prompts) {
        let tokens = loaded.chat_prompt(&[Message::new("user", prompt)])?;
        if tokens.len() + case.max_tokens > capacity {
            bail!(
                "{:?} needs {} tokens of context and --kv-memory {} only holds {capacity}",
                case.name,
                tokens.len() + case.max_tokens,
                args.kv_memory
            );
        }
        let params = GenerateParams {
            max_tokens: case.max_tokens,
            sampler: SamplerConfig::greedy(),
            ignore_eos: true,
            ..GenerateParams::default()
        };

        let (mut ttft, mut prompt_speed, mut generation_speed) = (Vec::new(), Vec::new(), Vec::new());
        for run in 0..args.warmup + args.runs {
            // Every run starts cold: nothing of the prompt is in the cache.
            session.clear();
            let started = Instant::now();
            let mut first_token = None;
            let tokenizer = loaded.tokenizer.clone();
            let out = generate(
                &loaded.model,
                backend,
                tokenizer,
                &mut session,
                &tokens,
                &params,
                |_| {
                    first_token.get_or_insert_with(|| started.elapsed());
                    ControlFlow::Continue(())
                },
            )?;
            if out.completion_tokens != case.max_tokens {
                bail!(
                    "{:?} generated {} tokens instead of {}",
                    case.name,
                    out.completion_tokens,
                    case.max_tokens
                );
            }
            let first_token = first_token.unwrap_or(out.prefill).as_secs_f64();
            let prompt_rate = tokens.len() as f64 / out.prefill.as_secs_f64();
            let generation_rate = out.completion_tokens as f64 / out.decode.as_secs_f64();
            let label = if run < args.warmup {
                "warm-up".to_owned()
            } else {
                format!("run {}/{}", run + 1 - args.warmup, args.runs)
            };
            eprintln!(
                "{}: {label}: first token {:.0} ms, prompt {prompt_rate:.1} tok/s, generation {generation_rate:.1} tok/s",
                case.name,
                first_token * 1e3
            );
            if run >= args.warmup {
                ttft.push(first_token * 1e3);
                prompt_speed.push(prompt_rate);
                generation_speed.push(generation_rate);
            }
        }
        reports.push(CaseReport {
            name: case.name.clone(),
            prompt_tokens: tokens.len(),
            generated_tokens: case.max_tokens,
            ttft_ms: Spread::of(&ttft),
            prompt_tokens_per_second: Spread::of(&prompt_speed),
            generation_tokens_per_second: Spread::of(&generation_speed),
        });
    }

    Ok(Report {
        temper: env!("CARGO_PKG_VERSION"),
        model: loaded.name.clone(),
        file: model.file_name().unwrap_or_default().to_string_lossy().into_owned(),
        file_bytes: model.metadata().map_or(0, |metadata| metadata.len()),
        backend: backend.name().to_owned(),
        system: System::detect(),
        warmup: args.warmup,
        runs: args.runs,
        cases: reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_range() {
        assert_eq!(
            Spread::of(&[3.0, 1.0, 2.0]),
            Spread {
                median: 2.0,
                min: 1.0,
                max: 3.0
            }
        );
        assert_eq!(
            Spread::of(&[4.0, 1.0, 2.0, 3.0]),
            Spread {
                median: 2.5,
                min: 1.0,
                max: 4.0
            }
        );
        assert_eq!(
            Spread::of(&[7.126]),
            Spread {
                median: 7.13,
                min: 7.13,
                max: 7.13
            }
        );
    }

    #[test]
    fn the_cases_in_the_repository_parse() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/cases.toml");
        let cases: CaseFile = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(cases.case.len(), 3);
        for case in &cases.case {
            assert!(
                Path::new(path).parent().unwrap().join(&case.prompt).is_file(),
                "{:?}",
                case.prompt
            );
            assert!(case.max_tokens > 0 && !case.name.is_empty());
        }
    }
}
