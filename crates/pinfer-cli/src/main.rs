//! The pinfer command-line tool. Subcommands: `inspect`, `tokenize` (M2),
//! `dump` (M3), `run`, `bench` and `eval` (M4).

mod bench;
mod common;
mod dump;
mod eval;
mod gemm;
mod gemv;
mod inspect;
mod kld;
mod ppl;
mod run;
mod tokenize;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use common::{EngineArgs, NumericsArg};
use pinfer_sample::SamplerConfig;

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
    /// Run the forward pass over a prompts file and write the golden layout
    /// (logits, per-layer hidden states, greedy continuation).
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
        /// Arithmetic of the forward pass (the golden tests use ref).
        #[arg(long, value_enum, default_value_t = NumericsArg::Ref)]
        numerics: NumericsArg,
    },
    /// Generate text from a prompt.
    Run(RunArgs),
    /// Measure prompt processing (ppN) and generation (tgN) speed as
    /// llama-bench defines them.
    Bench(BenchArgs),
    /// Measure the Q8_0 or Q4_0 matrix-vector kernel on a synthetic repacked matrix.
    Gemv(gemv::Args),
    /// Measure the prefill GEMM (Q8_0 or Q4_0) on a synthetic repacked
    /// matrix: GOP/s and the share of the SDOT peak.
    Gemm(gemm::Args),
    /// Compare against llama.cpp.
    Eval {
        #[command(subcommand)]
        what: EvalCommand,
    },
}

#[derive(Subcommand)]
enum EvalCommand {
    /// KL divergence against a `llama-perplexity --kl-divergence-base` file,
    /// on the file's tokens, with llama-perplexity's statistics.
    Kld {
        /// The GGUF file.
        file: PathBuf,
        /// The base log-probability file.
        #[arg(long, value_name = "FILE")]
        base: PathBuf,
        /// Use only the first N chunks.
        #[arg(long, value_name = "N")]
        chunks: Option<usize>,
        /// Worker threads (default: all cores). Results do not depend on it.
        #[arg(long, short = 't', value_name = "N")]
        threads: Option<usize>,
        #[arg(long, value_enum, default_value_t = NumericsArg::Quant)]
        numerics: NumericsArg,
        /// KV cache element type (default: f16 for quant, f32 for ref).
        #[arg(long, value_enum)]
        kv: Option<common::KvArg>,
        /// Also write pinfer's log-probabilities in the same format.
        #[arg(long, value_name = "FILE")]
        save_logits: Option<PathBuf>,
        /// Check that pinfer's tokenizer gives the base file's tokens for
        /// this text (the text llama-perplexity was run on).
        #[arg(long, value_name = "TEXT_FILE")]
        check_tokens: Option<PathBuf>,
        /// Write the statistics as JSON too.
        #[arg(long, value_name = "FILE")]
        json: Option<PathBuf>,
        /// Score the tokens one at a time (single-token forward passes, the
        /// decode path) instead of in one batch.
        #[arg(long)]
        stepwise: bool,
        /// Decode fusions: none, all (the default), or a list (see `bench --fuse`).
        #[arg(long, value_parser = pinfer_model::Fusions::parse, default_value = "all")]
        fuse: pinfer_model::Fusions,
        /// Do not use the decode fast path.
        #[arg(long)]
        no_fast: bool,
    },
    /// Perplexity of a text file with llama-perplexity's chunking and
    /// scoring. Each chunk's NLL is written as it finishes; running the same
    /// command again resumes.
    Ppl {
        /// The GGUF file.
        file: PathBuf,
        /// The text file.
        #[arg(long, value_name = "TEXT_FILE")]
        text: PathBuf,
        /// Per-chunk results (tab-separated); resumed if it exists.
        #[arg(long, value_name = "FILE")]
        out: PathBuf,
        /// Tokens per chunk.
        #[arg(long, short = 'c', value_name = "N", default_value_t = 512)]
        ctx: usize,
        /// Stop after the first N chunks (default: the whole text).
        #[arg(long, value_name = "N")]
        chunks: Option<usize>,
        /// Worker threads (default: all cores). Results do not depend on it.
        #[arg(long, short = 't', value_name = "N")]
        threads: Option<usize>,
        #[arg(long, value_enum, default_value_t = NumericsArg::Quant)]
        numerics: NumericsArg,
        /// KV cache element type (default: f16 for quant, f32 for ref).
        #[arg(long, value_enum)]
        kv: Option<common::KvArg>,
        #[command(flatten)]
        engine: EngineArgs,
    },
}

#[derive(Args)]
struct RunArgs {
    /// The GGUF file.
    file: PathBuf,
    /// The prompt.
    #[arg(long, short = 'p')]
    prompt: Option<String>,
    /// Read the prompt from a file.
    #[arg(long = "file", short = 'f', value_name = "FILE")]
    prompt_file: Option<PathBuf>,
    /// Tokens to generate.
    #[arg(
        long = "n-predict",
        short = 'n',
        value_name = "N",
        default_value_t = 128
    )]
    n_predict: usize,
    /// Wrap the prompt in ChatML turn markers (Qwen's chat format).
    #[arg(long)]
    chat: bool,
    /// System message (with --chat).
    #[arg(long, requires = "chat")]
    system: Option<String>,
    /// Temperature; 0 or below is greedy.
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    /// Top-k; 0 or below disables it.
    #[arg(long, default_value_t = 40)]
    top_k: i32,
    /// Top-p (nucleus); 1 disables it.
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// Min-p; 0 disables it.
    #[arg(long, default_value_t = 0.05)]
    min_p: f32,
    /// Repetition penalty; 1 disables it.
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    /// Tokens the penalties look back over.
    #[arg(long, default_value_t = 64)]
    repeat_last_n: usize,
    #[arg(long, default_value_t = 0.0)]
    frequency_penalty: f32,
    #[arg(long, default_value_t = 0.0)]
    presence_penalty: f32,
    /// Sampler seed.
    #[arg(long, short = 's', default_value_t = 0)]
    seed: u64,
    /// Context capacity (default: prompt + n-predict).
    #[arg(long, short = 'c', value_name = "N")]
    ctx: Option<usize>,
    /// Worker threads (default: all cores).
    #[arg(long, short = 't', value_name = "N")]
    threads: Option<usize>,
    #[arg(long, value_enum, default_value_t = NumericsArg::Quant)]
    numerics: NumericsArg,
    #[command(flatten)]
    engine: EngineArgs,
    /// Keep generating past end-of-turn tokens.
    #[arg(long)]
    ignore_eos: bool,
    /// Print the text of special tokens too.
    #[arg(long)]
    special: bool,
}

#[derive(Args)]
struct BenchArgs {
    /// The GGUF file.
    #[arg(required_unless_present = "model")]
    file: Option<PathBuf>,
    /// The GGUF file, as llama-bench spells it (the campaign runner does).
    #[arg(long, short = 'm', value_name = "FILE", conflicts_with = "file")]
    model: Option<PathBuf>,
    /// Prompt lengths (ppN tests), comma separated; 0 for none.
    #[arg(
        long = "n-prompt",
        short = 'p',
        value_delimiter = ',',
        default_value = "512"
    )]
    prompt: Vec<usize>,
    /// Generation lengths (tgN tests), comma separated; 0 for none.
    #[arg(
        long = "n-gen",
        short = 'n',
        value_delimiter = ',',
        default_value = "128"
    )]
    gen_: Vec<usize>,
    /// Cache depths to run every test at, comma separated.
    #[arg(
        long = "n-depth",
        short = 'd',
        value_delimiter = ',',
        default_value = "0"
    )]
    depth: Vec<usize>,
    /// Timed repetitions per test.
    #[arg(long = "repetitions", short = 'r', default_value_t = 5)]
    reps: usize,
    /// Thread counts, comma separated (default: all cores).
    #[arg(long, short = 't', value_delimiter = ',')]
    threads: Vec<usize>,
    #[arg(long, value_enum, default_value_t = NumericsArg::Quant)]
    numerics: NumericsArg,
    #[command(flatten)]
    engine: EngineArgs,
    /// Logical batch size (tokens per call that yields logits).
    #[arg(long = "batch-size", short = 'b', default_value_t = 2048)]
    batch: usize,
    /// Physical batch size (tokens per forward call).
    #[arg(long = "ubatch-size", default_value_t = 512)]
    ubatch: usize,
    /// Seed of the random benchmark tokens.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, short = 'o', value_enum, default_value_t = bench::Output::Md)]
    output: bench::Output,
    /// Skip the warm-up run.
    #[arg(long)]
    no_warmup: bool,
    /// tg: each step feeds back the best next token (arg-max of the head)
    /// instead of a random one, so that the head fusion has work to skip.
    #[arg(long)]
    greedy: bool,
    /// Print the per-op profile of the tg steps as JSON (needs a build with
    /// `--features prof`).
    #[arg(long)]
    prof: bool,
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
            numerics,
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
                numerics,
            },
        ),
        Some(Command::Run(a)) => run::run(
            &a.file,
            &run::RunOptions {
                prompt: a.prompt,
                file: a.prompt_file,
                n_predict: a.n_predict,
                chat: a.chat,
                system: a.system,
                sampler: SamplerConfig {
                    temperature: a.temp,
                    top_k: a.top_k,
                    top_p: a.top_p,
                    min_p: a.min_p,
                    repeat_penalty: a.repeat_penalty,
                    frequency_penalty: a.frequency_penalty,
                    presence_penalty: a.presence_penalty,
                    repeat_last_n: a.repeat_last_n,
                    seed: a.seed,
                },
                ctx: a.ctx,
                threads: a.threads,
                numerics: a.numerics,
                engine: a.engine,
                ignore_eos: a.ignore_eos,
                special: a.special,
            },
        ),
        Some(Command::Bench(a)) => bench::run(
            // clap requires exactly one of the two.
            &a.file.or(a.model).unwrap_or_default(),
            &bench::BenchOptions {
                prompt: a.prompt,
                n_gen: a.gen_,
                depth: a.depth,
                reps: a.reps,
                threads: if a.threads.is_empty() {
                    vec![common::default_threads()]
                } else {
                    a.threads
                },
                numerics: a.numerics,
                engine: a.engine,
                batch: a.batch,
                ubatch: a.ubatch,
                seed: a.seed,
                output: a.output,
                no_warmup: a.no_warmup,
                greedy: a.greedy,
                prof: a.prof,
            },
        ),
        Some(Command::Gemv(a)) => gemv::run(&a),
        Some(Command::Gemm(a)) => gemm::run(&a),
        Some(Command::Eval {
            what:
                EvalCommand::Kld {
                    file,
                    base,
                    chunks,
                    threads,
                    numerics,
                    kv,
                    save_logits,
                    check_tokens,
                    json,
                    stepwise,
                    fuse,
                    no_fast,
                },
        }) => eval::kld(
            &file,
            &eval::KldOptions {
                base,
                chunks,
                threads,
                numerics,
                kv,
                save_logits,
                check_tokens,
                json,
                stepwise,
                fuse,
                no_fast,
            },
        ),
        Some(Command::Eval {
            what:
                EvalCommand::Ppl {
                    file,
                    text,
                    out,
                    ctx,
                    chunks,
                    threads,
                    numerics,
                    kv,
                    engine,
                },
        }) => ppl::ppl(
            &file,
            &ppl::PplOptions {
                text,
                out,
                ctx,
                chunks,
                threads,
                numerics,
                kv,
                engine,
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
