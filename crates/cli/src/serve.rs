//! `temper serve`: the HTTP API.

use std::io::IsTerminal;
use std::net::IpAddr;
use std::path::PathBuf;

use anyhow::{Context, Result};
use temper_engine::service::{Engine, EngineConfig};
use temper_loader::gguf::GgufFile;
use temper_loader::tokenizer::Tokenizer;
use temper_server::AppState;
use tokio::net::TcpListener;
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use crate::backend::BackendKind;
use crate::cache;
use crate::config::{Layer, Settings};

#[derive(clap::Args)]
pub struct Args {
    /// Model to serve: a .gguf file, or something fetched with `temper pull`
    model: Option<String>,

    /// What runs the model [default: metal on macOS, cpu elsewhere]
    #[arg(short, long, value_enum)]
    backend: Option<BackendKind>,

    /// tokenizer.json to use [default: the one next to the model]
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Name the model is served under [default: its file name]
    #[arg(long)]
    alias: Option<String>,

    /// Address to listen on [default: 127.0.0.1]
    #[arg(long)]
    host: Option<String>,

    /// Port to listen on, 0 for any free one [default: 8080]
    #[arg(short, long)]
    port: Option<u16>,

    /// Memory for the key/value cache, in MiB. Decides how long a context fits [default: 512]
    #[arg(long)]
    kv_memory: Option<u64>,

    /// Load the model now instead of on the first request
    #[arg(long)]
    preload: bool,

    /// Free the model after this many seconds without requests [default: never]
    #[arg(long)]
    idle_unload: Option<u64>,

    /// Requests that may wait behind the one being served [default: 16]
    #[arg(long)]
    queue_depth: Option<usize>,

    /// Require this key as a bearer token on the API
    #[arg(long)]
    api_key: Option<String>,

    /// Configuration file [default: ~/.config/temper/config.toml, if it exists]
    #[arg(short, long)]
    config: Option<PathBuf>,
}

impl Args {
    fn layer(&self) -> Layer {
        Layer {
            model: self.model.clone(),
            tokenizer: self.tokenizer.clone(),
            alias: self.alias.clone(),
            backend: self.backend,
            host: self.host.clone(),
            port: self.port,
            kv_memory: self.kv_memory,
            queue_depth: self.queue_depth,
            // A flag that is absent says nothing; the other sources may still set it.
            preload: self.preload.then_some(true),
            idle_unload: self.idle_unload,
            api_key: self.api_key.clone(),
        }
    }
}

pub fn run(args: &Args) -> Result<()> {
    let config = args
        .config
        .clone()
        .or_else(|| std::env::var_os("TEMPER_CONFIG").map(PathBuf::from));
    let file = Layer::from_file(config.as_deref())?;
    let env = Layer::from_env(|name| std::env::var(name).ok())?;
    let settings = Settings::resolve(args.layer(), env, file)?;

    let level = match std::env::var("TEMPER_LOG") {
        Ok(level) => level
            .parse()
            .with_context(|| format!("TEMPER_LOG has an invalid value: {level:?}"))?,
        Err(_) => tracing::Level::INFO,
    };
    // Dependencies only get to speak when something is wrong.
    let targets = Targets::new()
        .with_default(tracing::Level::WARN)
        .with_target("temper", level);
    let log = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal());
    tracing_subscriber::registry().with(log).with(targets).init();

    // Look at the files now. Loading may only happen at the first request, and a
    // typo in the path should not wait until then to be noticed.
    let model = cache::resolve_model(&settings.model)?;
    GgufFile::open(&model).with_context(|| format!("failed to open {}", model.display()))?;
    match &settings.tokenizer {
        Some(path) => Tokenizer::from_file(path).map(drop),
        None => Tokenizer::for_model(&model).map(drop),
    }
    .context("failed to load the tokenizer")?;

    let host: IpAddr = settings
        .host
        .parse()
        .with_context(|| format!("{:?} is not an IP address", settings.host))?;
    if !host.is_loopback() && settings.api_key.is_none() {
        tracing::warn!("listening on {host} without an API key: anyone who can reach this port can use the model");
    }
    let name = match &settings.alias {
        Some(alias) => alias.clone(),
        None => model
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default(),
    };

    let config = EngineConfig {
        model,
        tokenizer: settings.tokenizer.clone(),
        kv_memory: settings.kv_memory << 20,
        queue_depth: settings.queue_depth,
        preload: settings.preload,
        idle_unload: settings.idle_unload,
    };
    let engine = match settings.backend {
        BackendKind::Cpu => Engine::spawn(config, || Ok(temper_backend_cpu::CpuBackend::new())),
        #[cfg(target_os = "macos")]
        BackendKind::Metal => Engine::spawn(config, || {
            temper_backend_metal::MetalBackend::new().map_err(|err| format!("could not start the Metal backend: {err}"))
        }),
        #[cfg(not(target_os = "macos"))]
        BackendKind::Metal => anyhow::bail!("the Metal backend only exists on macOS, use --backend cpu"),
    };
    let state = AppState::new(engine, &name).with_api_key(settings.api_key.as_deref());

    // The model runs on the engine's thread; these only move bytes.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let listener = TcpListener::bind((host, settings.port))
            .await
            .with_context(|| format!("failed to listen on {host}:{}", settings.port))?;
        let address = listener.local_addr()?;
        eprintln!("serving {name} ({}) on http://{address}", settings.backend.name());
        tokio::select! {
            result = temper_server::serve(listener, state) => result.context("the server stopped"),
            _ = tokio::signal::ctrl_c() => Ok(()),
        }
    })
}
