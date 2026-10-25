use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod backend;
mod bench;
mod cache;
mod config;
mod inspect;
mod perplexity;
mod pull;
mod run;
mod serve;

#[derive(Parser)]
#[command(name = "temper", version, about = "LLM inference on Apple Silicon")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Chat with a model in the terminal
    Run(run::Args),
    /// Download a model from the Hugging Face Hub
    Pull(pull::Args),
    /// Serve a model over an OpenAI-compatible HTTP API
    Serve(serve::Args),
    /// Time a model on fixed prompts and print the results as JSON
    Bench(bench::Args),
    /// Measure how well a model predicts a text, the way llama.cpp does
    Perplexity(perplexity::Args),
    /// Print the metadata and tensors of a GGUF file
    Inspect {
        /// Path to a .gguf file
        file: PathBuf,
        /// Skip the tensor list
        #[arg(long)]
        no_tensors: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run(args) => run::run(&args),
        Command::Serve(args) => serve::run(&args),
        Command::Pull(args) => pull::run(&args),
        Command::Bench(args) => bench::run(&args),
        Command::Perplexity(args) => perplexity::run(&args),
        Command::Inspect { file, no_tensors } => inspect::run(&file, !no_tensors),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
