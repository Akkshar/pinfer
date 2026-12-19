//! The pinfer command-line tool. Subcommands: `inspect`, `tokenize` (M2) and
//! `dump` (M3). `run`, `bench` and `eval` arrive in M4.

mod dump;
mod inspect;
mod tokenize;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "pinfer",
    version,
    about = "From-scratch LLM inference for the Raspberry Pi 5"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Dump a GGUF file's metadata and tensor table.
    Inspect {
        /// The GGUF file.
        file: PathBuf,
        /// Write JSON in the schema of `gguf-dump --json`.
        #[arg(long)]
        json: bool,
        /// Include whole arrays (like `gguf-dump --json-array`); otherwise
        /// only the first few elements are printed in the text form.
        #[arg(long)]
        arrays: bool,
        /// Leave out the tensor table.
        #[arg(long)]
        no_tensors: bool,
    },
    /// Encode text with the tokenizer stored in a GGUF file.
    Tokenize {
        /// The GGUF file.
        file: PathBuf,
        /// The text to encode (or use --hex-lines).
        text: Option<String>,
        /// Read one hex-encoded byte string per line (`-` for stdin); print one
        /// line of ids for each.
        #[arg(long, value_name = "FILE", conflicts_with = "text")]
        hex_lines: Option<PathBuf>,
        /// Treat special-token spellings (`<|im_start|>`) as ordinary text.
        #[arg(long)]
        no_special: bool,
        /// With --hex-lines: lines hold token ids; print the hex of the decoded bytes.
        #[arg(long, requires = "hex_lines")]
        decode: bool,
    },
    /// Run the f32 reference forward over a prompts file and write the golden
    /// layout (logits, per-layer hidden states, greedy continuation).
    Dump {
        /// The GGUF file.
        file: PathBuf,
        /// Prompts file: {"prompts":[{"id","ids"|"text"}],"greedy_new_tokens":N}.
        #[arg(long, value_name = "FILE")]
        prompts: PathBuf,
        /// Output directory (one sub-directory per prompt id).
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// Greedy tokens per prompt (default: greedy_new_tokens of the file).
        #[arg(long, value_name = "N")]
        greedy: Option<usize>,
        /// Worker threads (default: all cores). Results do not depend on it.
        #[arg(long, value_name = "N")]
        threads: Option<usize>,
        /// Candidates recorded at each greedy step.
        #[arg(long, value_name = "K", default_value_t = 8)]
        topk: usize,
        /// Context capacity (default: longest prompt + greedy tokens).
        #[arg(long, value_name = "N")]
        ctx: Option<usize>,
        /// Only these prompt ids, comma separated.
        #[arg(long, value_name = "ID,ID")]
        ids: Option<String>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        None => {
            println!(
                "pinfer {} (isa: {})",
                env!("CARGO_PKG_VERSION"),
                pinfer_kernels::active_isa()
            );
            Ok(())
        }
        Some(Command::Inspect {
            file,
            json,
            arrays,
            no_tensors,
        }) => inspect::run(
            &file,
            &inspect::Options {
                json,
                arrays,
                no_tensors,
            },
        ),
        Some(Command::Tokenize {
            file,
            text,
            hex_lines,
            no_special,
            decode,
        }) => tokenize::run(
            &file,
            &tokenize::Options {
                text,
                hex_lines,
                no_special,
                decode,
            },
        ),
        Some(Command::Dump {
            file,
            prompts,
            out,
            greedy,
            threads,
            topk,
            ctx,
            ids,
        }) => dump::run(
            &file,
            &dump::Options {
                prompts,
                out,
                greedy,
                threads,
                topk,
                ctx,
                only: ids,
            },
        ),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pinfer: {e}");
            ExitCode::FAILURE
        }
    }
}
