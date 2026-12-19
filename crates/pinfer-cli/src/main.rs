//! The pinfer command-line tool. Subcommands: `inspect`, `tokenize` (M2). `run`,
//! `bench`, `eval` and `dump` arrive in M3-M4.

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
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pinfer: {e}");
            ExitCode::FAILURE
        }
    }
}
