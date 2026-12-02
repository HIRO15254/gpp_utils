//! `uniform { lam0 }` and `cool { lam0 }` (SPEC sections 4.5 and 4.6): the
//! uniform all-pairs instance smoothing and its temperature part.
//!
//! `uniform` gives every vertex pair a score that starts near 1/2 and ends at
//! its adjacency value: `w1 = 1 - lam / 2` for an edge and `w0 = lam / 2` for
//! a non-edge, with `lam` falling linearly from `lam0` to 0 over the run.
//! With `d = size_a - size_b` and `|A| * |B| = (n^2 - d^2) / 4`,
//!
//! ```text
//! Φ_lam(x) = (w1 - w0) * cut(x) + w0 * |A| * |B| + alpha * d^2
//!          = (1 - lam) * f(x) + lam * (alpha - 1/8) * d^2 + lam * n^2 / 8
//! ```
//!
//! so under Swap (`d` fixed) it is SA on `f` at the temperature
//! `T / (1 - lam)`, and under Flip the balance coefficient changes as well.
//! `cool` keeps only the first term, `Φ_lam = (1 - lam) * f`: plain cooling
//! from `T / (1 - lam0)` to `T` in either neighborhood.
//!
//! The objective changes with the step count, so the loop compares scaled
//! differences instead of stored Φ values. Proposals, the Metropolis rule and
//! the select stream are those of [`super::sa`]; `lam0 = 0` reproduces `none`
//! bit for bit.

use super::harness::{Incumbent, JobContext, Search};
use crate::error::Result;
use crate::experiment::config::{Neighborhood, SmoothingSpec, SolverSpec};
use crate::graph_partition::{Graph, PartitionState};
use anyhow::ensure;
use rand::Rng;
use rand_mt::Mt19937GenRand64;

/// Which terms of the uniform smoothing a search keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Terms {
    /// Cut scale and balance coefficient (`uniform`).
    All,
    /// Cut scale only (`cool`).
    Temperature,
}

/// `Φ_lam(next) - Φ_lam(cur)` from the real scores and the size differences
/// before and after the move.
#[inline(always)]
pub(crate) fn scaled_delta(
    terms: Terms,
    lam: f64,
    alpha: f64,
    real_cur: f64,
    real_next: f64,
    d_cur: i64,
    d_next: i64,
) -> f64 {
    let scaled = (1.0 - lam) * (real_next - real_cur);
    match terms {
        Terms::Temperature => scaled,
        Terms::All => scaled + lam * (alpha - 0.125) * (d_next * d_next - d_cur * d_cur) as f64,
    }
}

/// One SA search under the time-dependent uniform smoothing.
pub(crate) struct UniformSearch<'a> {
    graph: &'a Graph,
    neighborhood: Neighborhood,
    alpha: f64,
    temperature: f64,
    terms: Terms,
    lam0: f64,
    max_steps: u64,
    state: PartitionState,
    select_rng: Mt19937GenRand64,
    /// Real score of the current solution.
    real_cur: f64,
    incumbent: Incumbent,
    applied: u64,
    completed: u64,
}

impl<'a> UniformSearch<'a> {
    pub(crate) fn new(
        context: &JobContext<'a>,
        temperature: f64,
        terms: Terms,
        lam0: f64,
    ) -> Result<Self> {
        context.validate()?;
        ensure!(
            temperature.is_finite() && temperature >= 0.0,
            "temperature must be finite and non-negative"
        );
        ensure!((0.0..=1.0).contains(&lam0), "lam0 must lie in [0, 1]");
        let state = context.initial_state()?;
        let solver = serde_json::to_vec(&SolverSpec::Sa {
            temperature,
            smoothing: SmoothingSpec::None,
        })?;
        let select_rng = context.search_rng(&solver, b"", b"select");
        let real_cur = state.score(context.alpha);
        let incumbent = Incumbent::new(&state, real_cur);
        Ok(Self {
            graph: context.graph,
            neighborhood: context.neighborhood,
            alpha: context.alpha,
            temperature,
            terms,
            lam0,
            max_steps: context.max_steps,
            state,
            select_rng,
            real_cur,
            incumbent,
            applied: 0,
            completed: 0,
        })
    }

    /// `lam` of the step that follows `completed` steps.
    #[inline(always)]
    pub(crate) fn lam(&self) -> f64 {
        self.lam0 * (1.0 - self.completed as f64 / self.max_steps as f64)
    }

    #[inline(always)]
    fn size_diff(&self) -> i64 {
        self.state.size_a() as i64 - self.state.size_b() as i64
    }

    /// The engine's Metropolis rule on the scaled difference.
    #[inline(always)]
    fn accepts(&mut self, delta: f64) -> bool {
        let t = self.temperature;
        delta < 0.0 || (t > 0.0 && self.select_rng.r#gen::<f64>() < (-delta / t).exp())
    }

    #[inline(always)]
    fn accepted(&mut self, real: f64) {
        self.real_cur = real;
        self.applied += 1;
        self.incumbent.offer(&self.state, real, self.completed);
    }

    #[inline(always)]
    fn step_flip(&mut self) {
        let v = self.select_rng.gen_range(0..self.graph.node_count());
        let next = self.state.flip_score(self.graph, v, self.alpha);
        let d_cur = self.size_diff();
        let d_next = d_cur + 2 - 4 * i64::from(self.state.partition()[v]);
        let delta = scaled_delta(
            self.terms,
            self.lam(),
            self.alpha,
            self.real_cur,
            next,
            d_cur,
            d_next,
        );
        self.completed += 1;
        if self.accepts(delta) {
            self.state.apply_flip(self.graph, v);
            self.accepted(next);
        }
    }

    /// The engine's `random_swap` draws; the size difference does not change.
    #[inline(always)]
    fn step_swap(&mut self) {
        let n = self.graph.node_count();
        let partition = self.state.partition();
        let a = loop {
            let v = self.select_rng.gen_range(0..n);
            if partition[v] {
                break v;
            }
        };
        let b = loop {
            let v = self.select_rng.gen_range(0..n);
            if !partition[v] {
                break v;
            }
        };
        let next = self.state.swap_score_across(self.graph, a, b, self.alpha);
        let d = self.size_diff();
        let delta = scaled_delta(
            self.terms,
            self.lam(),
            self.alpha,
            self.real_cur,
            next,
            d,
            d,
        );
        self.completed += 1;
        if self.accepts(delta) {
            self.state.apply_swap(self.graph, a, b);
            self.accepted(next);
        }
    }
}

impl Search for UniformSearch<'_> {
    fn advance(&mut self, until: u64) {
        match self.neighborhood {
            Neighborhood::Flip => {
                while self.completed < until {
                    self.step_flip();
                }
            }
            Neighborhood::Swap => {
                while self.completed < until {
                    self.step_swap();
                }
            }
        }
    }
    fn state(&self) -> &PartitionState {
        &self.state
    }
    fn incumbent(&self) -> &Incumbent {
        &self.incumbent
    }
    /// Φ of the current solution at the current `lam`, without the term
    /// `lam * n^2 / 8` that no move changes.
    fn phi_cur(&self) -> f64 {
        let d = self.size_diff();
        scaled_delta(self.terms, self.lam(), self.alpha, 0.0, self.real_cur, 0, d)
    }
    fn applied(&self) -> u64 {
        self.applied
    }
}
