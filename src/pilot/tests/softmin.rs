//! `softmin` against the enumeration of the Flip ball (SPEC 4.1).

use super::super::harness::Search;
use super::super::potential::{Potential, Softmin};
use super::super::sa::SaSearch;
use super::{
    ALPHA, Walk, assert_close, check_candidates, check_trajectory, context, naive_f, neighborhoods,
    random_partition, small_graphs,
};
use crate::experiment::config::Neighborhood;
use crate::graph_partition::{Graph, PartitionState};
use rand_mt::Mt19937GenRand64;

const BETAS: [f64; 5] = [0.25, 1.0, 4.0, 16.0, f64::INFINITY];
/// The SPEC asks for relative 1e-9; the implementation is far inside it.
const TOLERANCE: f64 = 1e-11;

/// `Δ_v = f(x with v flipped) - f(x)` for every vertex, by enumeration.
fn flip_deltas(graph: &Graph, x: &[bool], alpha: f64) -> Vec<f64> {
    let f = naive_f(graph, x, alpha);
    (0..x.len())
        .map(|v| {
            let mut y = x.to_vec();
            y[v] = !y[v];
            naive_f(graph, &y, alpha) - f
        })
        .collect()
}

/// `Φ_beta(x) = f(x) - (1/beta) * ln((1 + Σ_v exp(-beta * Δ_v)) / (n + 1))`
/// as written, and `Φ_inf(x) = f(x) + min(0, min_v Δ_v)`.
fn naive_softmin(graph: &Graph, x: &[bool], alpha: f64, beta: f64) -> f64 {
    let f = naive_f(graph, x, alpha);
    let deltas = flip_deltas(graph, x, alpha);
    if beta == f64::INFINITY {
        return f + deltas.iter().fold(0.0f64, |least, &delta| least.min(delta));
    }
    let sum: f64 = deltas.iter().map(|&delta| (-beta * delta).exp()).sum();
    let direct = f - ((1.0 + sum) / (x.len() + 1) as f64).ln() / beta;
    assert!(direct.is_finite(), "the direct formula overflowed");
    direct
}

/// The same value by log-sum-exp over the enumerated terms, for exponents
/// the direct formula cannot represent.
fn naive_softmin_scaled(graph: &Graph, x: &[bool], alpha: f64, beta: f64) -> f64 {
    let f = naive_f(graph, x, alpha);
    let mut exponents = vec![0.0];
    exponents.extend(
        flip_deltas(graph, x, alpha)
            .iter()
            .map(|&delta| -beta * delta),
    );
    let top = exponents.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled: f64 = exponents.iter().map(|&e| (e - top).exp()).sum();
    f - (top + scaled.ln() - ((x.len() + 1) as f64).ln()) / beta
}

fn histogram(potential: &Softmin) -> Vec<i64> {
    potential
        .histogram()
        .iter()
        .map(|&c| i64::from(c))
        .collect()
}

/// (i) and (ii) of the acceptance condition at random states: Φ(x) and the Φ
/// of every Flip and Swap candidate equal the enumeration, for unbalanced and
/// balanced partitions.
#[test]
fn softmin_matches_the_enumerated_ball_at_random_states() {
    let mut rng = Mt19937GenRand64::new(41);
    for (name, graph) in small_graphs() {
        let n = graph.node_count();
        for beta in BETAS {
            for balanced in [false, true] {
                let partition = random_partition(n, balanced, &mut rng);
                let mut state = PartitionState::new(&graph, partition.clone()).unwrap();
                let mut potential = Softmin::new(&graph, beta, ALPHA).unwrap();
                let phi = potential.attach(&graph, &state, ALPHA);
                assert_close(
                    phi,
                    naive_softmin(&graph, &partition, ALPHA, beta),
                    TOLERANCE,
                    &format!("{name} beta {beta}"),
                );
                check_candidates(
                    &graph,
                    ALPHA,
                    &mut state,
                    &mut potential,
                    &|y| naive_softmin(&graph, y, ALPHA, beta),
                    &histogram,
                    TOLERANCE,
                    &mut rng,
                );
            }
        }
    }
}

/// The same along SA trajectories on Φ itself (Flip and Swap, a warm
/// temperature): `phi_cur` after every step, all candidates at states in the
/// middle of the run, and the histogram against one rebuilt from scratch.
#[test]
fn softmin_matches_the_enumerated_ball_along_sa_trajectories() {
    let mut total = Walk::default();
    for (name, graph) in small_graphs() {
        for neighborhood in neighborhoods(&graph) {
            for (i, beta) in BETAS.into_iter().enumerate() {
                let steps = 400;
                let context = context(&graph, neighborhood, i as u64, steps);
                let potential = Softmin::new(&graph, beta, ALPHA).unwrap();
                let mut search = SaSearch::new(&context, 1.5, potential).unwrap();
                let walk = check_trajectory(
                    &graph,
                    &mut search,
                    steps,
                    150,
                    false,
                    &|x, _, _| naive_softmin(&graph, x, ALPHA, beta),
                    &histogram,
                    &|potential, state, _| {
                        assert_eq!(potential.histogram(), potential.histogram_of(state));
                    },
                    TOLERANCE,
                );
                assert!(
                    walk.applied >= 10 && walk.rejected >= 10,
                    "{name} {neighborhood:?} beta {beta}: {walk:?}"
                );
                total.add(&walk);
            }
        }
    }
    assert!(total.applied >= 5000 && total.rejected >= 5000, "{total:?}");
}

/// At temperature 0 only strict improvements of Φ are applied.
#[test]
fn softmin_descends_strictly_at_temperature_zero() {
    let mut total = Walk::default();
    for (_, graph) in small_graphs() {
        for neighborhood in neighborhoods(&graph) {
            for beta in [1.0, f64::INFINITY] {
                let steps = 1500;
                let context = context(&graph, neighborhood, 5, steps);
                let potential = Softmin::new(&graph, beta, ALPHA).unwrap();
                let mut search = SaSearch::new(&context, 0.0, potential).unwrap();
                let walk = check_trajectory(
                    &graph,
                    &mut search,
                    steps,
                    1500,
                    true,
                    &|x, _, _| naive_softmin(&graph, x, ALPHA, beta),
                    &histogram,
                    &|potential, state, _| {
                        assert_eq!(potential.histogram(), potential.histogram_of(state));
                    },
                    TOLERANCE,
                );
                total.add(&walk);
            }
        }
    }
    assert!(total.applied >= 200, "{total:?}");
}

/// Large `beta * |Δ|`: exponents far beyond the range of `exp` (dense graphs,
/// unbalanced partitions, a large `alpha`), one empty group, and the limit
/// `0 <= Φ_beta - Φ_inf <= ln(n + 1) / beta`.
#[test]
fn softmin_stays_exact_for_large_beta_and_extreme_states() {
    let complete = |n: usize| {
        let edges = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| [a, b]))
            .collect();
        Graph::from_edges(n, edges).unwrap()
    };
    let star = Graph::from_edges(40, (1..40).map(|v| [0, v]).collect()).unwrap();
    let graphs = [
        ("complete 14", complete(14)),
        ("star 40", star),
        (
            "random 60/10",
            super::generated(crate::experiment::config::GraphKind::Random, 60, 10.0, 3),
        ),
    ];
    let mut rng = Mt19937GenRand64::new(97);
    let mut overflowing = 0;
    for (name, graph) in &graphs {
        let n = graph.node_count();
        let mut partitions = vec![vec![true; n], vec![false; n]];
        let mut lopsided = vec![true; n];
        lopsided[0] = false;
        partitions.push(lopsided);
        partitions.push(random_partition(n, false, &mut rng));
        partitions.push(random_partition(n, true, &mut rng));
        for alpha in [ALPHA, 1.0] {
            for partition in &partitions {
                let mut state = PartitionState::new(graph, partition.clone()).unwrap();
                let mut limit = Softmin::new(graph, f64::INFINITY, alpha).unwrap();
                let phi_inf = limit.attach(graph, &state, alpha);
                assert_close(
                    phi_inf,
                    naive_softmin(graph, partition, alpha, f64::INFINITY),
                    TOLERANCE,
                    &format!("{name} inf"),
                );
                for beta in [16.0, 64.0, 700.0, 1e4, 1e7] {
                    let mut potential = Softmin::new(graph, beta, alpha).unwrap();
                    let phi = potential.attach(graph, &state, alpha);
                    assert!(phi.is_finite(), "{name} beta {beta}");
                    let reference = naive_softmin_scaled(graph, partition, alpha, beta);
                    assert_close(phi, reference, TOLERANCE, &format!("{name} beta {beta}"));
                    let largest = beta
                        * flip_deltas(graph, partition, alpha)
                            .iter()
                            .fold(0.0f64, |most, &delta| most.max(delta.abs()));
                    if largest > 709.0 {
                        overflowing += 1;
                    } else {
                        assert_close(
                            phi,
                            naive_softmin(graph, partition, alpha, beta),
                            TOLERANCE,
                            &format!("{name} beta {beta} (direct)"),
                        );
                    }
                    let gap = phi - phi_inf;
                    let bound = ((n + 1) as f64).ln() / beta;
                    assert!(
                        gap >= -1e-9 && gap <= bound + 1e-9,
                        "{name} beta {beta}: gap {gap} outside [0, {bound}]"
                    );
                    check_candidates(
                        graph,
                        alpha,
                        &mut state,
                        &mut potential,
                        &|y| naive_softmin_scaled(graph, y, alpha, beta),
                        &histogram,
                        TOLERANCE,
                        &mut rng,
                    );
                }
            }
        }
    }
    assert!(
        overflowing > 50,
        "only {overflowing} cases beyond exp's range"
    );
}

/// `beta` must be positive; a finite `beta` whose exponents are not finite is
/// rejected in favor of `"inf"`.
#[test]
fn softmin_rejects_invalid_beta() {
    let graph = super::mixed_graph();
    for beta in [0.0, -1.0, f64::NAN, f64::NEG_INFINITY, 1e308] {
        assert!(Softmin::new(&graph, beta, ALPHA).is_err(), "beta {beta}");
    }
    assert!(Softmin::new(&graph, f64::INFINITY, ALPHA).is_ok());
    assert!(Softmin::new(&graph, 1e-3, ALPHA).is_ok());
}

/// The ball is the Flip ball for both neighborhoods: a Swap job starts from
/// the same Φ as the direct evaluation of its balanced initial partition.
#[test]
fn softmin_uses_the_flip_ball_under_swap() {
    for (_, graph) in small_graphs() {
        if !graph.node_count().is_multiple_of(2) {
            continue;
        }
        let context = context(&graph, Neighborhood::Swap, 3, 10);
        let potential = Softmin::new(&graph, 1.0, ALPHA).unwrap();
        let search = SaSearch::new(&context, 1.0, potential).unwrap();
        let x = search.state().partition().to_vec();
        assert_eq!(x.iter().filter(|&&side| side).count() * 2, x.len());
        assert_close(
            search.phi_cur(),
            naive_softmin(&graph, &x, ALPHA, 1.0),
            TOLERANCE,
            "initial phi under swap",
        );
    }
}
