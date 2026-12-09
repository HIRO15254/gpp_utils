//! `gpp-pilot`: the smoothing pilot v1
//! (`experiments_sa_eo/smoothing_pilot_v1/SPEC.md`).

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use gpp_utils::pilot::{
    runner::{RESULTS_FILE, RunOptions, run_spec},
    spec::PilotSpec,
};

#[derive(Parser)]
#[command(
    name = "gpp-pilot",
    about = "Smoothing pilot v1: SA on smoothed objectives, measured on the real one"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run every job of a pilot specification that is not yet in
    /// results.jsonl of the output directory and append one JSON line per
    /// finished job.
    Run {
        /// Pilot specification (TOML).
        #[arg(long, value_name = "FILE")]
        spec: PathBuf,
        /// Output directory.
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// Worker threads (default: all cores).
        #[arg(long, value_name = "N")]
        threads: Option<usize>,
        /// Start no new job after this many seconds; running jobs finish.
        #[arg(long, value_name = "SECONDS")]
        max_seconds: Option<f64>,
        /// Print no progress to stderr.
        #[arg(long)]
        quiet: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    if let Err(error) = run(cli) {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> anyhow::Result<()> {
    match cli.command {
        Command::Run {
            spec,
            out,
            threads,
            max_seconds,
            quiet,
        } => {
            let spec = PilotSpec::load(&spec)?;
            let options = RunOptions {
                threads,
                max_seconds,
                quiet,
            };
            let summary = run_spec(&spec, &out, &options)?;
            println!(
                "{}: {} jobs, {} already done, {} run, {} not started",
                out.join(RESULTS_FILE).display(),
                summary.total,
                summary.already_done,
                summary.completed,
                summary.not_started
            );
            Ok(())
        }
    }
}
