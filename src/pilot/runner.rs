//! Job keys, the JSONL result record, parallel execution and resume
//! (SPEC section 6).
//!
//! `<out>/results.jsonl` holds one line per finished job, in completion
//! order. A job is identified by its key; a start skips every job whose key
//! is already in the file, so an interrupted run is resumed by running the
//! same command again. A job's line depends only on the job (apart from
//! `elapsed_ms`), not on the thread count or the order of execution.

use super::harness::{JobContext, Series};
use super::sa;
use super::spec::{Job, PilotSpec, SolverJob};
use crate::error::Result;
use crate::experiment::config::{GraphKind, GraphSpec, Neighborhood};
use crate::graph_partition::Graph;
use crate::optimization::CancellationToken;
use anyhow::{Context, anyhow, bail, ensure};
use fs2::FileExt;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The result file inside the output directory.
pub const RESULTS_FILE: &str = "results.jsonl";
/// Held exclusively by the process writing [`RESULTS_FILE`].
const LOCK_FILE: &str = ".pilot.lock";
/// Seconds between progress lines.
const PROGRESS_SECONDS: u64 = 5;

/// The graph of a job, as it appears in the record.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GraphInfo {
    pub kind: GraphKind,
    /// Vertex count.
    pub n: usize,
    /// The `expected_degree` generation parameter.
    pub d: f64,
    pub seed: u64,
    /// Content hash of the generated graph.
    pub hash: String,
}

impl GraphInfo {
    fn new(spec: &GraphSpec, graph: &Graph) -> Self {
        Self {
            kind: spec.kind,
            n: spec.node_count,
            d: spec.expected_degree,
            seed: spec.seed,
            hash: graph.content_hash(),
        }
    }
}

/// One line of `results.jsonl`. The solver tag and parameters of
/// [`SolverJob`] are fields of the same object (`"solver":"sa"`, `theta`,
/// `temperature`, `smoother`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Record {
    pub key: String,
    pub graph: GraphInfo,
    pub neighborhood: Neighborhood,
    #[serde(flatten)]
    pub solver: SolverJob,
    pub seed: u64,
    pub max_steps: u64,
    pub alpha: f64,
    pub steps: Vec<u64>,
    pub f_cur: Vec<f64>,
    pub f_best: Vec<f64>,
    pub phi_cur: Vec<f64>,
    pub basin_cur: Vec<f64>,
    pub basin_best: Vec<f64>,
    pub size_diff: Vec<u64>,
    pub applied: Vec<u64>,
    pub elapsed_ms: f64,
}

/// The unique key of a job: graph content hash, neighborhood, alpha bits,
/// step count, solver with its parameter bits (for SA the temperature bits
/// and the smoother kind with its parameter bits) and the run seed.
pub fn job_key(job: &Job, graph_hash: &str, alpha: f64, max_steps: u64) -> String {
    let neighborhood = match job.neighborhood {
        Neighborhood::Flip => "flip",
        Neighborhood::Swap => "swap",
    };
    format!(
        "pilot-v1|g={graph_hash}|{neighborhood}|alpha={:016x}|steps={max_steps}|{}|seed={}",
        alpha.to_bits(),
        job.solver.key_part(),
        job.seed
    )
}

/// Run one job on its graph and build its record.
pub fn run_job(
    graph: &Graph,
    info: &GraphInfo,
    job: &Job,
    alpha: f64,
    max_steps: u64,
) -> Result<Record> {
    let started = Instant::now();
    let context = JobContext {
        graph,
        neighborhood: job.neighborhood,
        alpha,
        seed: job.seed,
        max_steps,
    };
    let series = match &job.solver {
        SolverJob::Sa {
            temperature,
            smoother,
            ..
        } => sa::run(&context, *temperature, smoother)?,
    };
    let Series {
        steps,
        f_cur,
        f_best,
        phi_cur,
        basin_cur,
        basin_best,
        size_diff,
        applied,
    } = series;
    // Microsecond resolution.
    let elapsed_ms = (started.elapsed().as_secs_f64() * 1e6).round() / 1e3;
    Ok(Record {
        key: job_key(job, &info.hash, alpha, max_steps),
        graph: info.clone(),
        neighborhood: job.neighborhood,
        solver: job.solver.clone(),
        seed: job.seed,
        max_steps,
        alpha,
        steps,
        f_cur,
        f_best,
        phi_cur,
        basin_cur,
        basin_best,
        size_diff,
        applied,
        elapsed_ms,
    })
}

/// How to run a specification.
#[derive(Clone, Debug, Default)]
pub struct RunOptions {
    /// Worker threads; the rayon default (all cores) when `None`.
    pub threads: Option<usize>,
    /// Start no new job once this many seconds have passed; running jobs
    /// finish and the call returns normally.
    pub max_seconds: Option<f64>,
    /// Print no progress to stderr.
    pub quiet: bool,
}

/// What a call of [`run_spec`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunSummary {
    /// Jobs of the specification.
    pub total: usize,
    /// Jobs whose key was already in the result file.
    pub already_done: usize,
    /// Jobs run and written by this call.
    pub completed: usize,
    /// Jobs not started because of `max_seconds`.
    pub not_started: usize,
}

#[derive(Deserialize)]
struct KeyOnly {
    key: String,
}

/// The key of a complete result line; `None` for anything else.
fn line_key(line: &[u8]) -> Option<String> {
    serde_json::from_slice::<KeyOnly>(line)
        .ok()
        .map(|record| record.key)
}

/// Read the keys already in the result file and leave the file ready for
/// appending.
///
/// A line that does not parse is ignored. The last line may be broken by an
/// interrupted write: a tail without a final newline is cut off when it is
/// not a complete record (its job runs again) and gets its newline when it
/// is. Returns the keys and the number of ignored lines (a cut tail
/// included).
fn load_done(path: &Path) -> Result<(HashSet<String>, usize)> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok((HashSet::new(), 0));
        }
        Err(error) => return Err(error).with_context(|| format!("cannot read {}", path.display())),
    };
    let mut keys = HashSet::new();
    let mut ignored = 0;
    let mut rest = bytes.as_slice();
    while let Some(end) = rest.iter().position(|&byte| byte == b'\n') {
        let line = &rest[..end];
        rest = &rest[end + 1..];
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match line_key(line) {
            Some(key) => {
                keys.insert(key);
            }
            None => ignored += 1,
        }
    }
    if !rest.is_empty() {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| format!("cannot repair {}", path.display()))?;
        match line_key(rest) {
            Some(key) => {
                keys.insert(key);
                let mut file = file;
                std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0))?;
                file.write_all(b"\n")?;
            }
            None => {
                ignored += 1;
                file.set_len((bytes.len() - rest.len()) as u64)?;
            }
        }
    }
    Ok((keys, ignored))
}

/// Progress on stderr: `finished/total`, at most every
/// [`PROGRESS_SECONDS`] seconds and at the end.
struct Progress {
    total: usize,
    finished: AtomicUsize,
    started: Instant,
    last: Mutex<Instant>,
    quiet: bool,
}

impl Progress {
    fn print(&self, finished: usize) {
        eprintln!(
            "[gpp-pilot] {finished}/{} jobs ({:.0} s)",
            self.total,
            self.started.elapsed().as_secs_f64()
        );
    }

    fn job_finished(&self) {
        let finished = self.finished.fetch_add(1, Ordering::Relaxed) + 1;
        if self.quiet {
            return;
        }
        let mut last = self.last.lock().expect("progress lock");
        if last.elapsed() >= Duration::from_secs(PROGRESS_SECONDS) {
            *last = Instant::now();
            self.print(finished);
        }
    }
}

/// Run every job of `spec` that has no line in `<out>/results.jsonl` yet and
/// append one line per finished job.
pub fn run_spec(spec: &PilotSpec, out: &Path, options: &RunOptions) -> Result<RunSummary> {
    let started = Instant::now();
    let jobs = spec.jobs()?;
    if let Some(seconds) = options.max_seconds {
        ensure!(
            seconds.is_finite() && seconds >= 0.0,
            "max-seconds must be finite and non-negative"
        );
    }
    ensure!(options.threads != Some(0), "threads must be positive");

    let cancel = CancellationToken::new();
    let graphs = spec
        .graphs
        .iter()
        .map(|graph_spec| {
            let graph = Graph::generate(graph_spec, &cancel)
                .with_context(|| format!("cannot generate graph {graph_spec:?}"))?;
            let info = GraphInfo::new(graph_spec, &graph);
            Ok((graph, info))
        })
        .collect::<Result<Vec<_>>>()?;

    // Keys are unique and every smoother can run on its graph, before any
    // job starts.
    let mut keys = Vec::with_capacity(jobs.len());
    let mut seen = HashSet::with_capacity(jobs.len());
    for job in &jobs {
        let (graph, info) = &graphs[job.graph];
        match &job.solver {
            SolverJob::Sa { smoother, .. } => sa::check(graph, spec.alpha, smoother)
                .with_context(|| format!("{smoother:?} on graph {:?}", spec.graphs[job.graph]))?,
        }
        let key = job_key(job, &info.hash, spec.alpha, spec.max_steps);
        if !seen.insert(key.clone()) {
            bail!("the specification contains the job {key} twice");
        }
        keys.push(key);
    }
    drop(seen);

    std::fs::create_dir_all(out).with_context(|| format!("cannot create {}", out.display()))?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(out.join(LOCK_FILE))?;
    lock.try_lock_exclusive()
        .with_context(|| format!("another gpp-pilot is writing to {}", out.display()))?;

    let path = out.join(RESULTS_FILE);
    let (done, ignored) = load_done(&path)?;
    if ignored > 0 && !options.quiet {
        eprintln!(
            "[gpp-pilot] ignored {ignored} unreadable line(s) in {}",
            path.display()
        );
    }
    let pending: Vec<usize> = (0..jobs.len())
        .filter(|&index| !done.contains(&keys[index]))
        .collect();
    let already_done = jobs.len() - pending.len();
    let writer = Mutex::new(
        OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .with_context(|| format!("cannot open {}", path.display()))?,
    );
    let progress = Progress {
        total: jobs.len(),
        finished: AtomicUsize::new(already_done),
        started,
        last: Mutex::new(started),
        quiet: options.quiet,
    };
    if !options.quiet {
        progress.print(already_done);
    }
    let completed = AtomicUsize::new(0);
    let deadline = options.max_seconds.map(Duration::from_secs_f64);

    let mut builder = rayon::ThreadPoolBuilder::new();
    if let Some(threads) = options.threads {
        builder = builder.num_threads(threads);
    }
    let pool = builder.build().context("cannot start the thread pool")?;
    pool.install(|| {
        pending
            .par_iter()
            .with_max_len(1)
            .try_for_each(|&index| -> Result<()> {
                if deadline.is_some_and(|limit| started.elapsed() > limit) {
                    return Ok(());
                }
                let job = &jobs[index];
                let (graph, info) = &graphs[job.graph];
                let record = run_job(graph, info, job, spec.alpha, spec.max_steps)
                    .with_context(|| format!("job {}", keys[index]))?;
                debug_assert_eq!(record.key, keys[index]);
                let mut line = serde_json::to_string(&record)?;
                line.push('\n');
                {
                    // One write per line, so a line is whole or a broken tail.
                    let mut file = writer.lock().map_err(|_| anyhow!("writer lock poisoned"))?;
                    file.write_all(line.as_bytes())
                        .and_then(|()| file.flush())
                        .with_context(|| format!("cannot write {}", path.display()))?;
                }
                completed.fetch_add(1, Ordering::Relaxed);
                progress.job_finished();
                Ok(())
            })
    })?;
    let file: File = writer
        .into_inner()
        .map_err(|_| anyhow!("writer lock poisoned"))?;
    file.sync_all()?;
    FileExt::unlock(&lock)?;

    let completed = completed.into_inner();
    let summary = RunSummary {
        total: jobs.len(),
        already_done,
        completed,
        not_started: pending.len() - completed,
    };
    if !options.quiet {
        progress.print(already_done + completed);
    }
    Ok(summary)
}
