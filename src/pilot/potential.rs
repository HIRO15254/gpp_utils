//! The search objectives Φ of the pilot's SA (SPEC section 4).
//!
//! A [`Potential`] scores a proposed move and keeps whatever incremental data
//! its Φ needs in step with the real [`PartitionState`]. The SA loop calls
//! `try_flip` and then `accept_flip` when it accepts; it calls `try_swap`
//! and then exactly one of `accept_swap` / `reject_swap`. Between `try_swap`
//! and that call a potential may leave the state mid-move (`softmin` scores a
//! Swap after flipping its first vertex), which no one else observes.
//!
//! Notation: `g_v = deg(v) - 2 * cuts_at[v]` is the change of the cut size
//! when `v` flips and `d = size_a - size_b`. Flipping `v` changes the real
//! objective by `g_v + alpha * (4 - 4 * d)` for `v` in group A and by
//! `g_v + alpha * (4 + 4 * d)` for `v` in group B.

use crate::error::Result;
use crate::graph_partition::{Graph, PartitionState};
use anyhow::ensure;

/// A proposed solution: its search objective and its real objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) phi: f64,
    pub(crate) real: f64,
}

pub(crate) trait Potential {
    /// Start tracking `state`; returns Φ of it. The incumbent is `state`.
    fn attach(&mut self, graph: &Graph, state: &PartitionState, alpha: f64) -> f64;
    /// Score the flip of `v`; changes nothing the caller can observe.
    fn try_flip(
        &mut self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate;
    /// Apply the flip scored last.
    fn accept_flip(&mut self, graph: &Graph, state: &mut PartitionState, v: usize);
    /// Score the swap of `a` (group A) and `b` (group B).
    fn try_swap(
        &mut self,
        graph: &Graph,
        state: &mut PartitionState,
        alpha: f64,
        a: usize,
        b: usize,
    ) -> Candidate;
    /// Apply the swap scored last.
    fn accept_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, b: usize);
    /// Drop the swap scored last; `state` is again the one before `try_swap`.
    fn reject_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, b: usize);
    /// The incumbent became `state`, whose real score is `real`. A potential
    /// whose definition depends on the incumbent returns Φ of `state` under
    /// the new definition.
    #[inline(always)]
    fn rebase(&mut self, _state: &PartitionState, _real: f64) -> Option<f64> {
        None
    }
    /// The temperature of the Metropolis rule for the configured `t`.
    fn acceptance_temperature(&self, t: f64) -> f64 {
        t
    }
}

/// `size_a - size_b`.
#[inline(always)]
fn balance(state: &PartitionState) -> i64 {
    state.size_a() as i64 - state.size_b() as i64
}

/// `size_a - size_b` after `v` flips.
#[inline(always)]
fn balance_after_flip(state: &PartitionState, v: usize) -> i64 {
    balance(state) + 2 - 4 * i64::from(state.partition()[v])
}

/// The degrees as `i64`, in one contiguous array.
fn degrees(graph: &Graph) -> Vec<i64> {
    (0..graph.node_count())
        .map(|v| graph.degree(v) as i64)
        .collect()
}

/// `none`: `Φ = f`, with the expressions of the main engine's SA.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Plain;

impl Potential for Plain {
    fn attach(&mut self, _graph: &Graph, state: &PartitionState, alpha: f64) -> f64 {
        state.score(alpha)
    }
    #[inline(always)]
    fn try_flip(
        &mut self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate {
        let next = state.flip_score(graph, v, alpha);
        Candidate {
            phi: next,
            real: next,
        }
    }
    #[inline(always)]
    fn accept_flip(&mut self, graph: &Graph, state: &mut PartitionState, v: usize) {
        state.apply_flip(graph, v);
    }
    #[inline(always)]
    fn try_swap(
        &mut self,
        graph: &Graph,
        state: &mut PartitionState,
        alpha: f64,
        a: usize,
        b: usize,
    ) -> Candidate {
        let next = state.swap_score_across(graph, a, b, alpha);
        Candidate {
            phi: next,
            real: next,
        }
    }
    #[inline(always)]
    fn accept_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, b: usize) {
        state.apply_swap(graph, a, b);
    }
    #[inline(always)]
    fn reject_swap(&mut self, _graph: &Graph, _state: &mut PartitionState, _a: usize, _b: usize) {}
}

/// `softmin { beta }`: the local free energy over the Flip ball (the state
/// and its `n` Flip neighbors, whatever the job's neighborhood):
///
/// ```text
/// Φ_beta(x) = f(x) - (1/beta) * ln((1 + Σ_v exp(-beta * Δ_v(x))) / (n + 1))
/// Φ_inf(x)  = min(f(x), min_v f(x with v flipped))
/// ```
///
/// with `Δ_v` the change of `f` when `v` flips. `Φ_inf` is the limit
/// `f(x) + min(0, min_v Δ_v(x))` evaluated as a minimum of real scores, so
/// equal values are equal bits.
///
/// The potential keeps the integer histogram of `g_v` per side. Every value
/// is computed from a histogram, the cut size and `d` alone, so it carries no
/// accumulated rounding and is the same for the same solution on every path.
/// A candidate is scored on a copy of the histogram in which the flipped
/// vertex and its neighbors are moved between bins (`O(degree)` after the
/// copy of `4 * max degree + 2` counters); accepting it exchanges the copy
/// with the histogram.
#[derive(Clone, Debug)]
pub(crate) struct Softmin {
    beta: f64,
    /// The largest degree `G`; every `g_v` lies in `-G..=G`.
    span: i64,
    /// Bins per side: `2 * G + 1`.
    width: usize,
    /// `counts[side * width + (g + G)]`: vertices of that side (`1` = group
    /// A) with `g_v = g`, for the current solution.
    counts: Vec<i32>,
    /// The same for the candidate scored last.
    trial: Vec<i32>,
    /// `decay[k] = exp(-beta * k)` for `k` in `0..width` (finite `beta`).
    decay: Vec<f64>,
    degree: Vec<i64>,
    /// `ln(n + 1)`.
    ln_ball: f64,
}

/// The histogram of `state` for [`Softmin`].
fn gain_histogram(state: &PartitionState, degree: &[i64], span: i64, width: usize) -> Vec<i32> {
    let mut counts = vec![0; 2 * width];
    let cuts = state.cuts_at();
    for (v, &side) in state.partition().iter().enumerate() {
        let bin = span + width as i64 * i64::from(side) + degree[v] - 2 * cuts[v];
        counts[bin as usize] += 1;
    }
    counts
}

/// Move `histogram` from `state` to `state` with `v` flipped.
#[inline(always)]
fn shift_histogram(
    histogram: &mut [i32],
    degree: &[i64],
    span: i64,
    width: i64,
    graph: &Graph,
    state: &PartitionState,
    v: usize,
) {
    let partition = state.partition();
    let cuts = state.cuts_at();
    let side = partition[v];
    // `v` changes side and every edge at `v` changes its cut status.
    let g = degree[v] - 2 * cuts[v];
    histogram[(span + width * i64::from(side) + g) as usize] -= 1;
    histogram[(span + width * i64::from(!side) - g) as usize] += 1;
    for &u in graph.neighbors(v) {
        // The edge to `u` becomes cut when `u` is on the side `v` leaves
        // (`g_u` drops by 2) and uncut otherwise (`g_u` rises by 2).
        let from = span + width * i64::from(partition[u]) + degree[u] - 2 * cuts[u];
        let to = from + 2 - 4 * i64::from(partition[u] == side);
        histogram[from as usize] -= 1;
        histogram[to as usize] += 1;
    }
}

impl Softmin {
    pub(crate) fn new(graph: &Graph, beta: f64, alpha: f64) -> Result<Self> {
        ensure!(beta > 0.0, "softmin beta must be positive or \"inf\"");
        let degree = degrees(graph);
        let n = graph.node_count();
        let span = degree.iter().copied().max().unwrap_or(0);
        let width = 2 * span as usize + 1;
        let decay = if beta.is_finite() {
            // The largest exponent magnitude of a value: `beta * |Δ_v|`.
            let largest = beta * (span as f64 + alpha * (4 + 4 * n) as f64);
            ensure!(
                largest.is_finite(),
                "softmin beta is too large for this graph; use \"inf\""
            );
            (0..width).map(|k| (-beta * k as f64).exp()).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            beta,
            span,
            width,
            counts: vec![0; 2 * width],
            trial: vec![0; 2 * width],
            decay,
            degree,
            ln_ball: ((n + 1) as f64).ln(),
        })
    }

    /// The lowest occupied bin `lo` among `bins` (one side) and
    /// `Σ_k bins[lo + k] * exp(-beta * k)`; `None` for an empty side.
    #[inline(always)]
    fn side_sum(&self, bins: &[i32]) -> Option<(usize, f64)> {
        let lo = bins.iter().position(|&count| count != 0)?;
        let live = &bins[lo..];
        let weights = &self.decay[..live.len()];
        // Four partial sums in a fixed order: the same bits for the same
        // histogram, without one long dependency chain.
        let mut partial = [0.0f64; 4];
        let mut counts = live.chunks_exact(4);
        let mut factors = weights.chunks_exact(4);
        for (count, factor) in counts.by_ref().zip(factors.by_ref()) {
            for i in 0..4 {
                partial[i] += f64::from(count[i]) * factor[i];
            }
        }
        for (&count, &factor) in counts.remainder().iter().zip(factors.remainder()) {
            partial[0] += f64::from(count) * factor;
        }
        Some((lo, (partial[0] + partial[1]) + (partial[2] + partial[3])))
    }

    /// Φ of the solution `histogram` describes, whose cut size is `cut`,
    /// balance `d` and real score `real`.
    #[inline(always)]
    fn value(&self, histogram: &[i32], cut: i64, d: i64, real: f64, alpha: f64) -> f64 {
        let (side_b, side_a) = histogram.split_at(self.width);
        if self.beta == f64::INFINITY {
            // The best Flip neighbor of each side has that side's lowest
            // `g`; its score is the expression of `flip_score`.
            let mut best = real;
            for (bins, shift) in [(side_a, -2i64), (side_b, 2)] {
                if let Some(lo) = bins.iter().position(|&count| count != 0) {
                    let after = d + shift;
                    let score =
                        (cut + lo as i64 - self.span) as f64 + alpha * after as f64 * after as f64;
                    best = best.min(score);
                }
            }
            return best;
        }
        // ln(1 + Σ_v exp(-beta * Δ_v)) by log-sum-exp. Per side the sum is
        // `exp(lead) * side_sum` with `lead = -beta * Δ` of the side's lowest
        // `g`; `top` is the largest exponent among 0 and the leads, so every
        // factor below is at most 1 and every side sum at most `n`.
        let mut lead = [f64::NEG_INFINITY; 2];
        let mut sum = [0.0f64; 2];
        for (side, (bins, sign)) in [(side_b, 4i64), (side_a, -4)].into_iter().enumerate() {
            if let Some((lo, total)) = self.side_sum(bins) {
                let penalty = alpha * (4 + sign * d) as f64;
                lead[side] = -self.beta * ((lo as i64 - self.span) as f64 + penalty);
                sum[side] = total;
            }
        }
        let top = lead[0].max(lead[1]).max(0.0);
        let scaled = (-top).exp() + (lead[0] - top).exp() * sum[0] + (lead[1] - top).exp() * sum[1];
        real - (top + scaled.ln() - self.ln_ball) / self.beta
    }

    /// Move the trial histogram from `state` to `state` with `v` flipped.
    #[inline(always)]
    fn shift_trial(&mut self, graph: &Graph, state: &PartitionState, v: usize) {
        shift_histogram(
            &mut self.trial,
            &self.degree,
            self.span,
            self.width as i64,
            graph,
            state,
            v,
        );
    }

    /// Score the flip of `v` from `state`, whose histogram with `v` flipped
    /// is the trial histogram.
    #[inline(always)]
    fn score_trial(
        &self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate {
        let real = state.flip_score(graph, v, alpha);
        let cut = state.cut_edges() as i64 + self.degree[v] - 2 * state.cuts_at()[v];
        let d = balance_after_flip(state, v);
        Candidate {
            phi: self.value(&self.trial, cut, d, real, alpha),
            real,
        }
    }

    /// The histogram of the current solution.
    #[cfg(test)]
    pub(crate) fn histogram(&self) -> &[i32] {
        &self.counts
    }

    /// The histogram of `state`, built from scratch.
    #[cfg(test)]
    pub(crate) fn histogram_of(&self, state: &PartitionState) -> Vec<i32> {
        gain_histogram(state, &self.degree, self.span, self.width)
    }
}

impl Potential for Softmin {
    fn attach(&mut self, _graph: &Graph, state: &PartitionState, alpha: f64) -> f64 {
        self.counts = gain_histogram(state, &self.degree, self.span, self.width);
        self.value(
            &self.counts,
            state.cut_edges() as i64,
            balance(state),
            state.score(alpha),
            alpha,
        )
    }
    #[inline(always)]
    fn try_flip(
        &mut self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate {
        self.trial.copy_from_slice(&self.counts);
        self.shift_trial(graph, state, v);
        self.score_trial(graph, state, alpha, v)
    }
    #[inline(always)]
    fn accept_flip(&mut self, graph: &Graph, state: &mut PartitionState, v: usize) {
        state.apply_flip(graph, v);
        std::mem::swap(&mut self.counts, &mut self.trial);
    }
    #[inline(always)]
    fn try_swap(
        &mut self,
        graph: &Graph,
        state: &mut PartitionState,
        alpha: f64,
        a: usize,
        b: usize,
    ) -> Candidate {
        // Flip `a` for real, then score the flip of `b` from there.
        self.trial.copy_from_slice(&self.counts);
        self.shift_trial(graph, state, a);
        state.apply_flip(graph, a);
        self.shift_trial(graph, state, b);
        self.score_trial(graph, state, alpha, b)
    }
    #[inline(always)]
    fn accept_swap(&mut self, graph: &Graph, state: &mut PartitionState, _a: usize, b: usize) {
        state.apply_flip(graph, b);
        std::mem::swap(&mut self.counts, &mut self.trial);
    }
    #[inline(always)]
    fn reject_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, _b: usize) {
        state.apply_flip(graph, a);
    }
}

/// `kappa2 = m / Σ_{i<j} P2[i][j] = m / Σ_k C(deg(k), 2)`: the factor that
/// gives the 2-hop instance the total weight `m` of the graph.
pub(crate) fn kappa2(graph: &Graph) -> Result<f64> {
    let pairs: u64 = (0..graph.node_count())
        .map(|k| {
            let degree = graph.degree(k) as u64;
            degree * degree.saturating_sub(1) / 2
        })
        .sum();
    ensure!(
        pairs > 0,
        "twohop needs a vertex of degree at least 2 (the 2-hop graph is empty)"
    );
    Ok(graph.edges().len() as f64 / pairs as f64)
}

/// `twohop { lam }`: the cut of the smoothed instance
/// `(1 - lam) * A + lam * kappa2 * P2` with the real balance penalty,
///
/// ```text
/// Φ_lam(x) = (1 - lam) * cut_G(x) + lam * kappa2 * cut_P2(x) + alpha * d^2
/// ```
///
/// where `P2[i][j]` counts the common neighbors of `i != j` and
/// `cut_P2(x) = Σ_{i<j} P2[i][j] * [x_i != x_j] = Σ_k a_k * b_k` for the
/// numbers `a_k`, `b_k` of neighbors of `k` in group A and B. The potential
/// keeps the integer `cut_P2`; every value is computed from `cut_G`,
/// `cut_P2` and `d`.
#[derive(Clone, Debug)]
pub(crate) struct Twohop {
    /// `1 - lam`.
    direct: f64,
    /// `lam * kappa2`.
    indirect: f64,
    cut_p2: i64,
    /// `cut_P2` of the candidate scored last.
    pending: i64,
    degree: Vec<i64>,
}

impl Twohop {
    pub(crate) fn new(graph: &Graph, lam: f64) -> Result<Self> {
        ensure!((0.0..=1.0).contains(&lam), "twohop lam must lie in [0, 1]");
        Ok(Self {
            direct: 1.0 - lam,
            indirect: lam * kappa2(graph)?,
            cut_p2: 0,
            pending: 0,
            degree: degrees(graph),
        })
    }

    #[inline(always)]
    fn value(&self, cut: i64, cut_p2: i64, d: i64, alpha: f64) -> f64 {
        self.direct * cut as f64 + self.indirect * cut_p2 as f64 + alpha * d as f64 * d as f64
    }

    /// The change of `cut_P2` when `v` flips.
    ///
    /// A neighbor `k` of `v` has `same` neighbors on the side of `v` (`v`
    /// included) and `deg(k) - same` on the other. One of them changes side,
    /// so `a_k * b_k` changes by `2 * same - deg(k) - 1`, where `same` is
    /// `deg(k) - cuts_at[k]` for `k` on the side of `v` and `cuts_at[k]`
    /// otherwise: the change is `g_k - 1` or `-g_k - 1`.
    #[inline(always)]
    fn flip_p2(&self, graph: &Graph, state: &PartitionState, v: usize) -> i64 {
        let partition = state.partition();
        let cuts = state.cuts_at();
        let side = partition[v];
        let mut total = -self.degree[v];
        for &k in graph.neighbors(v) {
            let sign = 2 * i64::from(partition[k] == side) - 1;
            total += sign * (self.degree[k] - 2 * cuts[k]);
        }
        total
    }

    /// The tracked `cut_P2`.
    #[cfg(test)]
    pub(crate) fn cut_p2(&self) -> i64 {
        self.cut_p2
    }
}

impl Potential for Twohop {
    fn attach(&mut self, _graph: &Graph, state: &PartitionState, alpha: f64) -> f64 {
        // A vertex with `c` cut edges has `c` neighbors on the other side.
        self.cut_p2 = state
            .cuts_at()
            .iter()
            .zip(&self.degree)
            .map(|(&cut, &degree)| cut * (degree - cut))
            .sum();
        self.pending = self.cut_p2;
        self.value(state.cut_edges() as i64, self.cut_p2, balance(state), alpha)
    }
    #[inline(always)]
    fn try_flip(
        &mut self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate {
        self.pending = self.cut_p2 + self.flip_p2(graph, state, v);
        let cut = state.cut_edges() as i64 + self.degree[v] - 2 * state.cuts_at()[v];
        Candidate {
            phi: self.value(cut, self.pending, balance_after_flip(state, v), alpha),
            real: state.flip_score(graph, v, alpha),
        }
    }
    #[inline(always)]
    fn accept_flip(&mut self, graph: &Graph, state: &mut PartitionState, v: usize) {
        state.apply_flip(graph, v);
        self.cut_p2 = self.pending;
    }
    #[inline(always)]
    fn try_swap(
        &mut self,
        graph: &Graph,
        state: &mut PartitionState,
        alpha: f64,
        a: usize,
        b: usize,
    ) -> Candidate {
        // Flip `a`, then `b`. With `a` on its side, a common neighbor of `a`
        // and `b` has one more neighbor on the side of `b`, which adds 2 to
        // its term of the flip of `b`: the swap changes `cut_P2` by the two
        // flip changes plus `2 * P2[a][b]`. (`a` itself, when adjacent to
        // `b`, keeps its term: its neighbors do not move.)
        let common = graph
            .neighbors(b)
            .iter()
            .filter(|&&k| graph.has_edge(a, k))
            .count() as i64;
        self.pending = self.cut_p2
            + self.flip_p2(graph, state, a)
            + self.flip_p2(graph, state, b)
            + 2 * common;
        let cuts = state.cuts_at();
        let cut = state.cut_edges() as i64 + self.degree[a] - 2 * cuts[a] + self.degree[b]
            - 2 * cuts[b]
            + 2 * i64::from(graph.has_edge(a, b));
        Candidate {
            phi: self.value(cut, self.pending, balance(state), alpha),
            real: state.swap_score_across(graph, a, b, alpha),
        }
    }
    #[inline(always)]
    fn accept_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, b: usize) {
        state.apply_swap(graph, a, b);
        self.cut_p2 = self.pending;
    }
    #[inline(always)]
    fn reject_swap(&mut self, _graph: &Graph, _state: &mut PartitionState, _a: usize, _b: usize) {}
}

/// `refpull { gamma }`: attraction to the incumbent `r`,
///
/// ```text
/// Φ(x) = f(x) + gamma * min(h, n - h),   h = Hamming distance of x and r
/// ```
///
/// (the minimum removes the symmetry of exchanging the groups). `h` is
/// updated per move and reset when the incumbent changes.
#[derive(Clone, Debug)]
pub(crate) struct Refpull {
    gamma: f64,
    reference: Vec<bool>,
    n: i64,
    hamming: i64,
    /// `h` of the candidate scored last.
    pending: i64,
}

impl Refpull {
    pub(crate) fn new(graph: &Graph, gamma: f64) -> Result<Self> {
        ensure!(
            gamma.is_finite() && gamma >= 0.0,
            "refpull gamma must be finite and non-negative"
        );
        Ok(Self {
            gamma,
            reference: Vec::new(),
            n: graph.node_count() as i64,
            hamming: 0,
            pending: 0,
        })
    }

    #[inline(always)]
    fn value(&self, real: f64, hamming: i64) -> f64 {
        real + self.gamma * hamming.min(self.n - hamming) as f64
    }

    /// The change of `h` when `v` flips.
    #[inline(always)]
    fn toggled(&self, state: &PartitionState, v: usize) -> i64 {
        2 * i64::from(state.partition()[v] == self.reference[v]) - 1
    }

    /// The tracked Hamming distance to the reference.
    #[cfg(test)]
    pub(crate) fn hamming(&self) -> i64 {
        self.hamming
    }
}

impl Potential for Refpull {
    fn attach(&mut self, _graph: &Graph, state: &PartitionState, alpha: f64) -> f64 {
        self.reference = state.partition().to_vec();
        self.hamming = 0;
        self.pending = 0;
        self.value(state.score(alpha), 0)
    }
    #[inline(always)]
    fn try_flip(
        &mut self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate {
        self.pending = self.hamming + self.toggled(state, v);
        let real = state.flip_score(graph, v, alpha);
        Candidate {
            phi: self.value(real, self.pending),
            real,
        }
    }
    #[inline(always)]
    fn accept_flip(&mut self, graph: &Graph, state: &mut PartitionState, v: usize) {
        state.apply_flip(graph, v);
        self.hamming = self.pending;
    }
    #[inline(always)]
    fn try_swap(
        &mut self,
        graph: &Graph,
        state: &mut PartitionState,
        alpha: f64,
        a: usize,
        b: usize,
    ) -> Candidate {
        self.pending = self.hamming + self.toggled(state, a) + self.toggled(state, b);
        let real = state.swap_score_across(graph, a, b, alpha);
        Candidate {
            phi: self.value(real, self.pending),
            real,
        }
    }
    #[inline(always)]
    fn accept_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, b: usize) {
        state.apply_swap(graph, a, b);
        self.hamming = self.pending;
    }
    #[inline(always)]
    fn reject_swap(&mut self, _graph: &Graph, _state: &mut PartitionState, _a: usize, _b: usize) {}
    #[inline(always)]
    fn rebase(&mut self, state: &PartitionState, real: f64) -> Option<f64> {
        self.reference.copy_from_slice(state.partition());
        self.hamming = 0;
        Some(self.value(real, 0))
    }
}

/// `stun { g }`: stochastic tunneling,
///
/// ```text
/// Φ(x) = 1 - exp(-g * (f(x) - f0)),   f0 = real score of the incumbent
/// ```
///
/// The configured temperature `T` is the effective one: the Metropolis rule
/// uses `g * T`, because `Φ ≈ g * (f - f0)` near `f0`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stun {
    g: f64,
    floor: f64,
}

impl Stun {
    pub(crate) fn new(g: f64) -> Result<Self> {
        ensure!(
            g.is_finite() && g > 0.0,
            "stun g must be finite and positive"
        );
        Ok(Self { g, floor: 0.0 })
    }

    #[inline(always)]
    fn value(&self, real: f64) -> f64 {
        1.0 - (-self.g * (real - self.floor)).exp()
    }

    #[inline(always)]
    fn candidate(&self, real: f64) -> Candidate {
        Candidate {
            phi: self.value(real),
            real,
        }
    }
}

impl Potential for Stun {
    fn attach(&mut self, _graph: &Graph, state: &PartitionState, alpha: f64) -> f64 {
        self.floor = state.score(alpha);
        self.value(self.floor)
    }
    #[inline(always)]
    fn try_flip(
        &mut self,
        graph: &Graph,
        state: &PartitionState,
        alpha: f64,
        v: usize,
    ) -> Candidate {
        self.candidate(state.flip_score(graph, v, alpha))
    }
    #[inline(always)]
    fn accept_flip(&mut self, graph: &Graph, state: &mut PartitionState, v: usize) {
        state.apply_flip(graph, v);
    }
    #[inline(always)]
    fn try_swap(
        &mut self,
        graph: &Graph,
        state: &mut PartitionState,
        alpha: f64,
        a: usize,
        b: usize,
    ) -> Candidate {
        self.candidate(state.swap_score_across(graph, a, b, alpha))
    }
    #[inline(always)]
    fn accept_swap(&mut self, graph: &Graph, state: &mut PartitionState, a: usize, b: usize) {
        state.apply_swap(graph, a, b);
    }
    #[inline(always)]
    fn reject_swap(&mut self, _graph: &Graph, _state: &mut PartitionState, _a: usize, _b: usize) {}
    #[inline(always)]
    fn rebase(&mut self, _state: &PartitionState, real: f64) -> Option<f64> {
        self.floor = real;
        Some(self.value(real))
    }
    fn acceptance_temperature(&self, t: f64) -> f64 {
        self.g * t
    }
}
