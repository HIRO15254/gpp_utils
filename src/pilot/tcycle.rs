//! `tcycle { len, decay }`: thermal cycling (Möbius et al., PRL 79, 4297,
//! 1997) on the real objective, Flip neighborhood only.
//!
//! The search keeps an anchor, the best local minimum reached by a quench so
//! far. One cycle copies the anchor, heats it with `len` Metropolis steps at
//! the heating temperature, then quenches it: zero-temperature sweeps over
//! the vertices in a random order, flipping a vertex when that lowers `f`
//! strictly, until a whole sweep flips nothing. The quenched minimum becomes
//! the new anchor when its score is not larger than the anchor's; otherwise
//! the search returns to the anchor. The first cycle quenches the initial
//! partition without heating.
//!
//! Every Metropolis proposal and every vertex looked at by a quench is one
//! step of the budget, so `max_steps` counts the same unit of work as SA.
//! The heating temperature is the job's temperature, constant
//! (`decay = false`) or falling linearly to 0 over the run (`decay = true`).
//! The incumbent is offered every visited solution, as in SA.

use super::harness::{Incumbent, JobContext, Search};
use crate::error::Result;
use crate::experiment::config::{Neighborhood, SmoothingSpec, SolverSpec};
use crate::graph_partition::{Graph, PartitionState};
use anyhow::ensure;
use rand::{Rng, seq::SliceRandom};
use rand_mt::Mt19937GenRand64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Metropolis steps left in the heating of this cycle.
    Heat(u64),
    /// Position in the sweep order and whether this sweep flipped a vertex.
    Quench { pos: usize, improved: bool },
}

pub(crate) struct TcycleSearch<'a> {
    graph: &'a Graph,
    alpha: f64,
    temperature: f64,
    len: u64,
    decay: bool,
    max_steps: u64,
    state: PartitionState,
    select_rng: Mt19937GenRand64,
    order: Vec<usize>,
    phase: Phase,
    real_cur: f64,
    anchor: Vec<bool>,
    anchor_score: f64,
    incumbent: Incumbent,
    applied: u64,
    completed: u64,
    cycles: u64,
}

impl<'a> TcycleSearch<'a> {
    pub(crate) fn new(
        context: &JobContext<'a>,
        temperature: f64,
        len: u64,
        decay: bool,
    ) -> Result<Self> {
        context.validate()?;
        ensure!(
            context.neighborhood == Neighborhood::Flip,
            "tcycle supports the Flip neighborhood only"
        );
        ensure!(
            temperature.is_finite() && temperature >= 0.0,
            "temperature must be finite and non-negative"
        );
        ensure!(len > 0, "tcycle len must be positive");
        let state = context.initial_state()?;
        let solver = serde_json::to_vec(&SolverSpec::Sa {
            temperature,
            smoothing: SmoothingSpec::None,
        })?;
        let mut select_rng = context.search_rng(&solver, b"", b"tcycle");
        let mut order: Vec<usize> = (0..context.graph.node_count()).collect();
        order.shuffle(&mut select_rng);
        let real_cur = state.score(context.alpha);
        let incumbent = Incumbent::new(&state, real_cur);
        Ok(Self {
            graph: context.graph,
            alpha: context.alpha,
            temperature,
            len,
            decay,
            max_steps: context.max_steps,
            anchor: state.partition().to_vec(),
            state,
            select_rng,
            order,
            phase: Phase::Quench {
                pos: 0,
                improved: false,
            },
            real_cur,
            anchor_score: f64::INFINITY,
            incumbent,
            applied: 0,
            completed: 0,
            cycles: 0,
        })
    }

    /// Heating temperature of the step that follows `completed` steps.
    #[inline(always)]
    fn heat_temperature(&self) -> f64 {
        if self.decay {
            self.temperature * (1.0 - self.completed as f64 / self.max_steps as f64)
        } else {
            self.temperature
        }
    }

    #[inline(always)]
    fn apply(&mut self, v: usize, next: f64) {
        self.state.apply_flip(self.graph, v);
        self.real_cur = next;
        self.applied += 1;
        self.incumbent.offer(&self.state, next, self.completed);
    }

    /// End of a quench: keep the minimum or go back to the anchor, then heat.
    fn end_cycle(&mut self) {
        self.cycles += 1;
        if self.real_cur <= self.anchor_score {
            self.anchor.copy_from_slice(self.state.partition());
            self.anchor_score = self.real_cur;
        } else {
            self.state = PartitionState::new(self.graph, self.anchor.clone())
                .expect("the anchor is a valid partition of the graph");
            self.real_cur = self.anchor_score;
        }
        self.phase = Phase::Heat(self.len);
    }

    #[inline(always)]
    fn step(&mut self) {
        match self.phase {
            Phase::Heat(left) => {
                let v = self.select_rng.gen_range(0..self.graph.node_count());
                let next = self.state.flip_score(self.graph, v, self.alpha);
                let delta = next - self.real_cur;
                let t = self.heat_temperature();
                self.completed += 1;
                if delta < 0.0 || (t > 0.0 && self.select_rng.r#gen::<f64>() < (-delta / t).exp()) {
                    self.apply(v, next);
                }
                self.phase = if left > 1 {
                    Phase::Heat(left - 1)
                } else {
                    self.order.shuffle(&mut self.select_rng);
                    Phase::Quench {
                        pos: 0,
                        improved: false,
                    }
                };
            }
            Phase::Quench { pos, mut improved } => {
                let v = self.order[pos];
                let next = self.state.flip_score(self.graph, v, self.alpha);
                self.completed += 1;
                if next < self.real_cur {
                    self.apply(v, next);
                    improved = true;
                }
                if pos + 1 < self.order.len() {
                    self.phase = Phase::Quench {
                        pos: pos + 1,
                        improved,
                    };
                } else if improved {
                    self.phase = Phase::Quench {
                        pos: 0,
                        improved: false,
                    };
                } else {
                    self.end_cycle();
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn cycles(&self) -> u64 {
        self.cycles
    }

    #[cfg(test)]
    pub(crate) fn anchor_score(&self) -> f64 {
        self.anchor_score
    }

    #[cfg(test)]
    pub(crate) fn real_cur(&self) -> f64 {
        self.real_cur
    }
}

impl Search for TcycleSearch<'_> {
    fn advance(&mut self, until: u64) {
        while self.completed < until {
            self.step();
        }
    }
    fn state(&self) -> &PartitionState {
        &self.state
    }
    fn incumbent(&self) -> &Incumbent {
        &self.incumbent
    }
    fn phi_cur(&self) -> f64 {
        self.real_cur
    }
    fn applied(&self) -> u64 {
        self.applied
    }
}
