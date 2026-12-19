//! The pinfer command-line tool. Subcommands (run, bench, eval, dump,
//! inspect) arrive in M2-M4.

fn main() {
    println!(
        "pinfer {} (isa: {})",
        env!("CARGO_PKG_VERSION"),
        pinfer_kernels::active_isa()
    );
}
