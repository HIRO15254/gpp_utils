//! What every solver of the pilot shares: the job context (initial partition
//! and RNG derivation of the main engine), the incumbent, and the checkpoint
//! measurement on the real objective.
//!
//! A solver implements [`Search`] and is driven by [`run_measured`].
//! Measurement reads the search through shared references and draws from its
//! own RNG streams, so it cannot change a trajectory.

use crate::error::Result;
use crate::experiment::config::{Measurement, Neighborhood};
use crate::experiment::measurement::checkpoints;
use crate::graph_partition::{BestImprovement, Graph, NonFinite, PartitionState};
use crate::optimization::{CancellationToken, rng_for};
use anyhow::ensure;
use rand::{Rng, seq::SliceRandom};
use rand_mt::Mt19937GenRand64;

/// Step limit of one basin descent, as in the baseline.
pub const MAX_BASIN_STEPS: u64 = 10_000;

/// The problem and seed of one job: the real objective is
/// `f(x) = cut(x) + alpha * (size_a - size_b)^2` on `graph`.
#[derive(Clone, Copy, Debug)]
pub struct JobContext<'a> {
    pub graph: &'a Graph,
    pub neighborhood: Neighborhood,
    pub alpha: f64,
    pub seed: u64,
    pub max_steps: u64,
}

impl<'a> JobContext<'a> {
    /// The checks `run_one` makes on the same quantities.
    pub fn validate(&self) -> Result<()> {
        let n = self.graph.node_count();
        ensure!(n >= 2, "node_count must be at least 2");
        ensure!(
            self.alpha.is_finite() && self.alpha >= 0.0,
            "alpha must be finite and non-negative"
        );
        let nf = n as f64;
        ensure!(
            (nf * (nf - 1.0) / 2.0 + self.alpha * nf * nf).is_finite(),
            "maximum possible score is not finite"
        );
        ensure!(self.max_steps > 0, "max_steps must be positive");
        ensure!(
            self.neighborhood == Neighborhood::Flip || n.is_multiple_of(2),
            "swap requires an even node count"
        );
        Ok(())
    }

    /// The neighborhood label of the engine's RNG derivations.
    pub fn neighborhood_label(&self) -> &'static [u8] {
        match self.neighborhood {
            Neighborhood::Flip => b"flip",
            Neighborhood::Swap => b"swap",
        }
    }

    /// The initial partition of the main engine (`Engine::new`): one `bool`
    /// per vertex from the `initial` stream; for Swap the first half `true`,
    /// shuffled with the same stream after those draws.
    pub fn initial_state(&self) -> Result<PartitionState> {
        let hash = self.graph.content_hash();
        let seed = self.seed.to_le_bytes();
        let mut init = rng_for(&[
            hash.as_bytes(),
            self.neighborhood_label(),
            &seed,
            b"initial",
        ]);
        let n = self.graph.node_count();
        let mut partition: Vec<bool> = (0..n).map(|_| init.r#gen()).collect();
        if self.neighborhood == Neighborhood::Swap {
            partition.fill(false);
            for x in partition.iter_mut().take(n / 2) {
                *x = true;
            }
            partition.shuffle(&mut init);
        }
        PartitionState::new(self.graph, partition)
    }

    /// A search stream of the main engine: graph hash, neighborhood, seed,
    /// alpha bits, the JSON of the solver condition, the fitness definition
    /// version (empty for SA), `algorithm-v1` and the purpose label
    /// (`select`, `tie`, ...).
    pub fn search_rng(
        &self,
        solver_json: &[u8],
        fitness_version: &[u8],
        purpose: &[u8],
    ) -> Mt19937GenRand64 {
        let hash = self.graph.content_hash();
        rng_for(&[
            hash.as_bytes(),
            self.neighborhood_label(),
            &self.seed.to_le_bytes(),
            &self.alpha.to_bits().to_le_bytes(),
            solver_json,
            fitness_version,
            b"algorithm-v1",
            purpose,
        ])
    }
}

/// The visited solution with the smallest real score; the first one among
/// equals. The initial solution counts.
#[derive(Clone, Debug)]
pub struct Incumbent {
    partition: Vec<bool>,
    score: f64,
    step: u64,
}

impl Incumbent {
    /// The incumbent of a search that has visited only `state`, whose real
    /// score is `score`.
    pub fn new(state: &PartitionState, score: f64) -> Self {
        Self {
            partition: state.partition().to_vec(),
            score,
            step: 0,
        }
    }

    pub fn partition(&self) -> &[bool] {
        &self.partition
    }

    /// The real score of the incumbent.
    pub fn score(&self) -> f64 {
        self.score
    }

    /// The step count after which the incumbent was first visited.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Replace the incumbent by `state` when its real score `score` is
    /// strictly smaller; returns whether it was replaced.
    #[inline(always)]
    pub fn offer(&mut self, state: &PartitionState, score: f64, step: u64) -> bool {
        if score < self.score {
            self.score = score;
            self.partition.copy_from_slice(state.partition());
            self.step = step;
            true
        } else {
            false
        }
    }
}

/// A solver of the pilot, as the measurement sees it.
pub trait Search {
    /// Run steps until the completed step count is `until`.
    fn advance(&mut self, until: u64);
    /// The current solution.
    fn state(&self) -> &PartitionState;
    fn incumbent(&self) -> &Incumbent;
    /// The search objective of the current solution.
    fn phi_cur(&self) -> f64;
    /// Applied (accepted) moves so far.
    fn applied(&self) -> u64;
}

/// The measured columns of one job, one entry per checkpoint.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Series {
    pub steps: Vec<u64>,
    /// Real score of the current solution.
    pub f_cur: Vec<f64>,
    /// Real score of the incumbent.
    pub f_best: Vec<f64>,
    /// Search objective of the current solution.
    pub phi_cur: Vec<f64>,
    /// Real score at the end of the descent from the current solution.
    pub basin_cur: Vec<f64>,
    /// Real score at the end of the descent from the incumbent.
    pub basin_best: Vec<f64>,
    /// `|size_a - size_b|` of the current solution.
    pub size_diff: Vec<u64>,
    /// Applied moves so far.
    pub applied: Vec<u64>,
}

/// Checkpoint measurement of one job.
///
/// Basins are best-improvement descents on the real objective in the job's
/// neighborhood, the procedure of `experiment::runner::basin` without
/// smoothing, with the tie streams of `measure_basins` (current solution)
/// and `measure_best_basin` (incumbent). The incumbent's basin is reused
/// while the incumbent partition is unchanged.
pub struct Measurer<'a> {
    context: JobContext<'a>,
    hash: String,
    wanted: Vec<u64>,
    next: usize,
    scan: BestImprovement,
    best_basin: Option<(Vec<bool>, f64)>,
    cancel: CancellationToken,
    series: Series,
}

impl<'a> Measurer<'a> {
    /// A measurement on the baseline's logarithmic checkpoints
    /// (`0, 1..9, 10..90, ..., max_steps`).
    pub fn new(context: &JobContext<'a>) -> Self {
        Self {
            context: *context,
            hash: context.graph.content_hash(),
            wanted: checkpoints(&Measurement::default(), context.max_steps),
            next: 0,
            scan: BestImprovement::new(context.neighborhood, context.alpha, NonFinite::Compare),
            best_basin: None,
            cancel: CancellationToken::new(),
            series: Series::default(),
        }
    }

    /// The next checkpoint to record, if any is left.
    pub fn next_checkpoint(&self) -> Option<u64> {
        self.wanted.get(self.next).copied()
    }

    /// Record the checkpoint `step`, which must be [`Self::next_checkpoint`].
    pub fn record(
        &mut self,
        step: u64,
        state: &PartitionState,
        incumbent: &Incumbent,
        phi_cur: f64,
        applied: u64,
    ) -> Result<()> {
        ensure!(
            self.next_checkpoint() == Some(step),
            "step {step} is not the next checkpoint"
        );
        let alpha = self.context.alpha;
        let basin_cur = self.basin_of_current(step, state)?;
        let basin_best = self.basin_of_incumbent(incumbent.partition())?;
        let series = &mut self.series;
        series.steps.push(step);
        series.f_cur.push(state.score(alpha));
        series.f_best.push(incumbent.score());
        series.phi_cur.push(phi_cur);
        series.basin_cur.push(basin_cur);
        series.basin_best.push(basin_best);
        series
            .size_diff
            .push(state.size_a().abs_diff(state.size_b()) as u64);
        series.applied.push(applied);
        self.next += 1;
        Ok(())
    }

    /// The measured series.
    pub fn finish(self) -> Series {
        self.series
    }

    /// `basin_real` of the main runner: the tie stream of `measure_basins`.
    fn basin_of_current(&mut self, step: u64, state: &PartitionState) -> Result<f64> {
        let seed = self.context.seed.to_le_bytes();
        let step = step.to_le_bytes();
        let mut ties = rng_for(&[self.hash.as_bytes(), &seed, &step, b"basin-real-ties"]);
        self.descend(state.clone(), &mut ties)
    }

    /// `basin_best` of the main runner: the tie stream and the cache of
    /// `measure_best_basin`.
    fn basin_of_incumbent(&mut self, best: &[bool]) -> Result<f64> {
        if let Some((partition, value)) = &self.best_basin
            && partition == best
        {
            return Ok(*value);
        }
        let alpha = self.context.alpha.to_bits().to_le_bytes();
        let seed = self.context.seed.to_le_bytes();
        let partition = best.iter().map(|&x| u8::from(x)).collect::<Vec<_>>();
        let mut ties = rng_for(&[
            self.hash.as_bytes(),
            self.context.neighborhood_label(),
            &alpha,
            &seed,
            &partition,
            b"basin-best-real-v1",
        ]);
        let state = PartitionState::new(self.context.graph, best.to_vec())?;
        let value = self.descend(state, &mut ties)?;
        self.best_basin = Some((best.to_vec(), value));
        Ok(value)
    }

    /// Best-improvement descent from `state` on the real objective for at
    /// most [`MAX_BASIN_STEPS`] scans; the real score where it stops.
    fn descend(&mut self, mut state: PartitionState, ties: &mut Mt19937GenRand64) -> Result<f64> {
        let graph = self.context.graph;
        let alpha = self.context.alpha;
        let mut evaluations = 0u64;
        let mut current = state.score(alpha);
        self.scan.track(graph, &state);
        let mut steps = 0;
        while steps < MAX_BASIN_STEPS {
            steps += 1;
            let found = self.scan.scan_tracked(
                graph,
                &state,
                current,
                ties,
                &self.cancel,
                &mut evaluations,
            )?;
            match found {
                Some((mv, best)) => {
                    self.scan.apply(graph, &mut state, mv);
                    current = best;
                }
                None => break,
            }
        }
        Ok(state.score(alpha))
    }
}

/// Run `search` to `context.max_steps`, recording every checkpoint.
pub fn run_measured<S: Search>(context: &JobContext<'_>, search: &mut S) -> Result<Series> {
    let mut measurer = Measurer::new(context);
    let mut completed = 0;
    while let Some(until) = measurer.next_checkpoint() {
        if until > completed {
            search.advance(until);
            completed = until;
        }
        measurer.record(
            until,
            search.state(),
            search.incumbent(),
            search.phi_cur(),
            search.applied(),
        )?;
    }
    Ok(measurer.finish())
}
