//! The SA loop of the pilot (SPEC section 3), shared by every smoother.
//!
//! Proposal, acceptance rule and random draws are those of the main engine's
//! real-objective SA (`sa_real_flip` / `sa_real_swap`): one select stream,
//! derived as the engine derives it for the same temperature **without
//! smoothing**, so every smoother of a job sees common random numbers and
//! `none` reproduces the engine bit for bit.

use super::harness::{Incumbent, JobContext, Search, Series, run_measured};
use super::potential::{Candidate, Plain, Potential, Refpull, Softmin, Stun, Twohop};
use super::spec::Smoother;
use super::tcycle::TcycleSearch;
use super::uniform::{Terms, UniformSearch};
use crate::error::Result;
use crate::experiment::config::{Neighborhood, SmoothingSpec, SolverSpec};
use crate::graph_partition::{Graph, PartitionState};
use anyhow::ensure;
use rand::Rng;
use rand_mt::Mt19937GenRand64;

/// One SA search on the objective `P`.
pub(crate) struct SaSearch<'a, P> {
    graph: &'a Graph,
    neighborhood: Neighborhood,
    alpha: f64,
    /// The temperature of the Metropolis rule (`g * T` for `stun`).
    t_accept: f64,
    state: PartitionState,
    potential: P,
    select_rng: Mt19937GenRand64,
    /// Φ of the current solution under the current definition.
    phi_cur: f64,
    incumbent: Incumbent,
    applied: u64,
    completed: u64,
}

impl<'a, P: Potential> SaSearch<'a, P> {
    pub(crate) fn new(
        context: &JobContext<'a>,
        temperature: f64,
        mut potential: P,
    ) -> Result<Self> {
        context.validate()?;
        ensure!(
            temperature.is_finite() && temperature >= 0.0,
            "temperature must be finite and non-negative"
        );
        let state = context.initial_state()?;
        let solver = serde_json::to_vec(&SolverSpec::Sa {
            temperature,
            smoothing: SmoothingSpec::None,
        })?;
        let select_rng = context.search_rng(&solver, b"", b"select");
        let incumbent = Incumbent::new(&state, state.score(context.alpha));
        let phi_cur = potential.attach(context.graph, &state, context.alpha);
        Ok(Self {
            graph: context.graph,
            neighborhood: context.neighborhood,
            alpha: context.alpha,
            t_accept: potential.acceptance_temperature(temperature),
            state,
            potential,
            select_rng,
            phi_cur,
            incumbent,
            applied: 0,
            completed: 0,
        })
    }

    /// The Metropolis rule of the engine on `delta = phi - phi_cur`:
    /// `delta < 0.0 || (t > 0.0 && u < (-delta / t).exp())`, with `u` drawn
    /// from the select stream only when the right operand is evaluated.
    #[inline(always)]
    fn accepts(&mut self, phi: f64) -> bool {
        let delta = phi - self.phi_cur;
        let t = self.t_accept;
        delta < 0.0 || (t > 0.0 && self.select_rng.r#gen::<f64>() < (-delta / t).exp())
    }

    /// Bookkeeping of an applied move: the state is already the candidate.
    #[inline(always)]
    fn accepted(&mut self, candidate: Candidate) {
        self.phi_cur = candidate.phi;
        self.applied += 1;
        if self
            .incumbent
            .offer(&self.state, candidate.real, self.completed)
            && let Some(phi) = self.potential.rebase(&self.state, candidate.real)
        {
            // The definition of Φ changed with the incumbent.
            self.phi_cur = phi;
        }
    }

    /// One Flip step: a uniform vertex.
    #[inline(always)]
    fn step_flip(&mut self) {
        let v = self.select_rng.gen_range(0..self.graph.node_count());
        let candidate = self
            .potential
            .try_flip(self.graph, &self.state, self.alpha, v);
        self.completed += 1;
        if self.accepts(candidate.phi) {
            self.potential.accept_flip(self.graph, &mut self.state, v);
            self.accepted(candidate);
        }
    }

    /// One Swap step: uniform vertex draws until one lands in group A, then
    /// until one lands in group B (the engine's `random_swap`).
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
        let candidate = self
            .potential
            .try_swap(self.graph, &mut self.state, self.alpha, a, b);
        self.completed += 1;
        if self.accepts(candidate.phi) {
            self.potential
                .accept_swap(self.graph, &mut self.state, a, b);
            self.accepted(candidate);
        } else {
            self.potential
                .reject_swap(self.graph, &mut self.state, a, b);
        }
    }

    /// One step of the job's neighborhood.
    #[cfg(test)]
    pub(crate) fn step(&mut self) {
        match self.neighborhood {
            Neighborhood::Flip => self.step_flip(),
            Neighborhood::Swap => self.step_swap(),
        }
    }

    /// The state and the potential, to score candidates directly.
    #[cfg(test)]
    pub(crate) fn parts_mut(&mut self) -> (&mut PartitionState, &mut P) {
        (&mut self.state, &mut self.potential)
    }

    #[cfg(test)]
    pub(crate) fn potential(&self) -> &P {
        &self.potential
    }

    #[cfg(test)]
    pub(crate) fn completed(&self) -> u64 {
        self.completed
    }

    #[cfg(test)]
    pub(crate) fn neighborhood(&self) -> Neighborhood {
        self.neighborhood
    }
}

impl<P: Potential> Search for SaSearch<'_, P> {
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
    fn phi_cur(&self) -> f64 {
        self.phi_cur
    }
    fn applied(&self) -> u64 {
        self.applied
    }
}

/// Run one SA job at the configured `temperature` and measure it.
pub fn run(context: &JobContext<'_>, temperature: f64, smoother: &Smoother) -> Result<Series> {
    let graph = context.graph;
    match *smoother {
        Smoother::None => run_measured(context, &mut SaSearch::new(context, temperature, Plain)?),
        Smoother::Softmin { beta } => {
            let potential = Softmin::new(graph, beta.0, context.alpha)?;
            run_measured(
                context,
                &mut SaSearch::new(context, temperature, potential)?,
            )
        }
        Smoother::Twohop { lam } => {
            let potential = Twohop::new(graph, lam)?;
            run_measured(
                context,
                &mut SaSearch::new(context, temperature, potential)?,
            )
        }
        Smoother::Refpull { gamma } => {
            let potential = Refpull::new(graph, gamma)?;
            run_measured(
                context,
                &mut SaSearch::new(context, temperature, potential)?,
            )
        }
        Smoother::Stun { g } => {
            let potential = Stun::new(g)?;
            run_measured(
                context,
                &mut SaSearch::new(context, temperature, potential)?,
            )
        }
        Smoother::Uniform { lam0 } => run_measured(
            context,
            &mut UniformSearch::new(context, temperature, Terms::All, lam0)?,
        ),
        Smoother::Cool { lam0 } => run_measured(
            context,
            &mut UniformSearch::new(context, temperature, Terms::Temperature, lam0)?,
        ),
        Smoother::Geocool { ratio, stages } => run_measured(
            context,
            &mut UniformSearch::geometric(context, temperature, ratio, stages)?,
        ),
        Smoother::Tcycle { len, decay } => run_measured(
            context,
            &mut TcycleSearch::new(context, temperature, len, decay)?,
        ),
    }
}

/// Fail early when `smoother` cannot run on `graph` (SPEC 4.2: a graph
/// without a vertex of degree 2 has an empty 2-hop instance).
pub fn check(graph: &Graph, alpha: f64, smoother: &Smoother) -> Result<()> {
    smoother.validate()?;
    match *smoother {
        Smoother::Softmin { beta } => Softmin::new(graph, beta.0, alpha).map(drop),
        Smoother::Twohop { lam } => Twohop::new(graph, lam).map(drop),
        Smoother::None
        | Smoother::Refpull { .. }
        | Smoother::Stun { .. }
        | Smoother::Uniform { .. }
        | Smoother::Cool { .. }
        | Smoother::Geocool { .. }
        | Smoother::Tcycle { .. } => Ok(()),
    }
}
