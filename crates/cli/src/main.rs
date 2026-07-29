use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod inspect;
mod run;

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
