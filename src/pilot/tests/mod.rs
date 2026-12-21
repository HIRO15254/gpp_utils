//! Tests of the pilot: the acceptance conditions of SPEC sections 3 to 6.
//!
//! The references in this module are written from the definitions alone:
//! they score explicit partitions from the edge list, enumerate neighbors and
//! build matrices, and share no code with `super::potential`.

mod none;
mod refpull;
mod runner;
mod softmin;
mod stun;
mod tcycle;
mod twohop;
mod uniform;

use super::harness::{Incumbent, JobContext, Search};
use super::potential::Potential;
use super::sa::SaSearch;
use crate::experiment::config::{GraphKind, GraphSpec, Neighborhood};
use crate::graph_partition::{Graph, PartitionState};
use crate::optimization::CancellationToken;
use rand::{Rng, seq::SliceRandom};
use rand_mt::Mt19937GenRand64;

const ALPHA: f64 = 0.05;

fn graph_spec(kind: GraphKind, node_count: usize, expected_degree: f64, seed: u64) -> GraphSpec {
    GraphSpec {
        kind,
        node_count,
        expected_degree,
        seed,
    }
}

fn generated(kind: GraphKind, node_count: usize, expected_degree: f64, seed: u64) -> Graph {
    Graph::generate(
        &graph_spec(kind, node_count, expected_degree, seed),
        &CancellationToken::new(),
    )
    .unwrap()
}

/// A star, a triangle, a path, a pendant edge and isolated vertices in one
/// graph of 24 vertices.
fn mixed_graph() -> Graph {
    let mut edges: Vec<[usize; 2]> = (1..8).map(|v| [0, v]).collect();
    edges.extend([[8, 9], [9, 10], [8, 10]]);
    edges.extend((11..16).map(|v| [v, v + 1]));
    edges.extend([[17, 18], [3, 9], [5, 12]]);
    Graph::from_edges(24, edges).unwrap()
}

/// Small random and geometric graphs (30 to 60 vertices), some with isolated
/// and degree-1 vertices, one with an odd vertex count.
fn small_graphs() -> Vec<(&'static str, Graph)> {
    vec![
        ("random 30/3", generated(GraphKind::Random, 30, 3.0, 1)),
        ("random 47/6", generated(GraphKind::Random, 47, 6.0, 2)),
        ("random 60/10", generated(GraphKind::Random, 60, 10.0, 3)),
        (
            "geometric 40/5",
            generated(GraphKind::Geometric, 40, 5.0, 4),
        ),
        (
            "geometric 60/8",
            generated(GraphKind::Geometric, 60, 8.0, 5),
        ),
        ("mixed 24", mixed_graph()),
    ]
}

fn context(graph: &Graph, neighborhood: Neighborhood, seed: u64, max_steps: u64) -> JobContext<'_> {
    JobContext {
        graph,
        neighborhood,
        alpha: ALPHA,
        seed,
        max_steps,
    }
}

/// The neighborhoods a graph supports (Swap needs an even vertex count).
fn neighborhoods(graph: &Graph) -> Vec<Neighborhood> {
    if graph.node_count().is_multiple_of(2) {
        vec![Neighborhood::Flip, Neighborhood::Swap]
    } else {
        vec![Neighborhood::Flip]
    }
}

/// A uniformly random partition (`balanced`: exactly half in group A).
fn random_partition(n: usize, balanced: bool, rng: &mut Mt19937GenRand64) -> Vec<bool> {
    if balanced {
        let mut partition: Vec<bool> = (0..n).map(|v| v < n / 2).collect();
        partition.shuffle(rng);
        partition
    } else {
        (0..n).map(|_| rng.r#gen()).collect()
    }
}

/// Cut size of `x`, from the edge list.
fn naive_cut(graph: &Graph, x: &[bool]) -> f64 {
    graph.edges().iter().filter(|&&[a, b]| x[a] != x[b]).count() as f64
}

/// `size_a - size_b` of `x`.
fn naive_balance(x: &[bool]) -> f64 {
    let size_a = x.iter().filter(|&&side| side).count() as f64;
    size_a - (x.len() as f64 - size_a)
}

/// The real objective `cut + alpha * (size_a - size_b)^2` of `x`.
fn naive_f(graph: &Graph, x: &[bool], alpha: f64) -> f64 {
    let d = naive_balance(x);
    naive_cut(graph, x) + alpha * d * d
}

/// `|a - b| <= tolerance * max(1, |a|, |b|)`.
#[track_caller]
fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance * scale,
        "{what}: {actual:e} differs from the reference {expected:e} by {:e}",
        (actual - expected).abs()
    );
}

/// The state is the incremental state of its own partition.
#[track_caller]
fn assert_state_consistent(graph: &Graph, state: &PartitionState) {
    let fresh = PartitionState::new(graph, state.partition().to_vec()).unwrap();
    assert_eq!(state.cuts_at(), fresh.cuts_at());
    assert_eq!(state.cut_edges(), fresh.cut_edges());
    assert_eq!(state.size_a(), fresh.size_a());
}

/// Score every Flip candidate and Swap candidates of `state` with
/// `potential` and compare each Φ with `naive` of the explicitly changed
/// partition and each real score with [`naive_f`] (bits). Scoring must leave
/// the state and the potential's data (`snapshot`) unchanged.
///
/// Swap candidates are all pairs of a group-A and a group-B vertex when there
/// are at most 600, otherwise all adjacent pairs and 400 random ones.
#[allow(clippy::too_many_arguments)]
fn check_candidates<P: Potential>(
    graph: &Graph,
    alpha: f64,
    state: &mut PartitionState,
    potential: &mut P,
    naive: &dyn Fn(&[bool]) -> f64,
    snapshot: &dyn Fn(&P) -> Vec<i64>,
    tolerance: f64,
    rng: &mut Mt19937GenRand64,
) {
    let n = graph.node_count();
    let x = state.partition().to_vec();
    let data = snapshot(potential);
    for v in 0..n {
        let candidate = potential.try_flip(graph, state, alpha, v);
        let mut y = x.clone();
        y[v] = !y[v];
        assert_close(candidate.phi, naive(&y), tolerance, &format!("flip {v}"));
        assert_eq!(
            candidate.real.to_bits(),
            naive_f(graph, &y, alpha).to_bits(),
            "real score of flip {v}"
        );
        assert_eq!(state.partition(), x, "flip {v} changed the state");
        assert_eq!(snapshot(potential), data, "flip {v} changed the potential");
    }
    let side_a: Vec<usize> = (0..n).filter(|&v| x[v]).collect();
    let side_b: Vec<usize> = (0..n).filter(|&v| !x[v]).collect();
    if side_a.is_empty() || side_b.is_empty() {
        return;
    }
    let mut pairs = Vec::new();
    if side_a.len() * side_b.len() <= 600 {
        for &a in &side_a {
            pairs.extend(side_b.iter().map(|&b| (a, b)));
        }
    } else {
        for &[u, w] in graph.edges() {
            if x[u] != x[w] {
                pairs.push(if x[u] { (u, w) } else { (w, u) });
            }
        }
        for _ in 0..400 {
            pairs.push((
                side_a[rng.gen_range(0..side_a.len())],
                side_b[rng.gen_range(0..side_b.len())],
            ));
        }
    }
    for (a, b) in pairs {
        let candidate = potential.try_swap(graph, state, alpha, a, b);
        potential.reject_swap(graph, state, a, b);
        let mut y = x.clone();
        y[a] = false;
        y[b] = true;
        assert_close(
            candidate.phi,
            naive(&y),
            tolerance,
            &format!("swap {a} {b}"),
        );
        assert_eq!(
            candidate.real.to_bits(),
            naive_f(graph, &y, alpha).to_bits(),
            "real score of swap {a} {b}"
        );
        assert_eq!(state.partition(), x, "swap {a} {b} changed the state");
        assert_eq!(
            snapshot(potential),
            data,
            "swap {a} {b} changed the potential"
        );
    }
    assert_state_consistent(graph, state);
}

/// Φ of a partition given the incumbent partition and its real score.
type NaivePhi<'a> = dyn Fn(&[bool], &[bool], f64) -> f64 + 'a;

/// What [`check_trajectory`] saw.
#[derive(Debug, Default)]
struct Walk {
    applied: u64,
    rejected: u64,
    incumbent_updates: u64,
}

impl Walk {
    fn add(&mut self, other: &Walk) {
        self.applied += other.applied;
        self.rejected += other.rejected;
        self.incumbent_updates += other.incumbent_updates;
    }
}

/// Step `search` `steps` times. After every step:
///
/// - the partition is unchanged, or changed by one flip (Flip) or by one
///   exchange across the groups (Swap), and `applied` counts the changes;
/// - the incumbent is the first visited partition of minimal [`naive_f`],
///   tracked here independently;
/// - `phi_cur` is `naive(partition, incumbent partition, incumbent score)`;
/// - with `monotone` (temperature 0 and a Φ that does not depend on the
///   incumbent) every applied move lowers `phi_cur` strictly;
/// - the state and the potential's data are consistent (`consistent`).
///
/// Every `probe_every` steps, and at the end, all candidates are checked with
/// [`check_candidates`].
#[allow(clippy::too_many_arguments)]
fn check_trajectory<P: Potential>(
    graph: &Graph,
    search: &mut SaSearch<'_, P>,
    steps: u64,
    probe_every: u64,
    monotone: bool,
    naive: &NaivePhi<'_>,
    snapshot: &dyn Fn(&P) -> Vec<i64>,
    consistent: &dyn Fn(&P, &PartitionState, &Incumbent),
    tolerance: f64,
) -> Walk {
    let mut rng = Mt19937GenRand64::new(steps);
    let mut walk = Walk::default();
    let mut best = search.state().partition().to_vec();
    let mut best_f = naive_f(graph, &best, ALPHA);
    let mut best_step = 0;
    assert_close(
        search.phi_cur(),
        naive(&best, &best, best_f),
        tolerance,
        "initial phi",
    );
    for step in 1..=steps {
        let before = search.state().partition().to_vec();
        let phi_before = search.phi_cur();
        let applied_before = search.applied();
        search.step();
        assert_eq!(search.completed(), step);
        let after = search.state().partition().to_vec();
        let changed: Vec<usize> = (0..after.len())
            .filter(|&v| before[v] != after[v])
            .collect();
        if changed.is_empty() {
            walk.rejected += 1;
            assert_eq!(search.applied(), applied_before);
            assert_eq!(search.phi_cur().to_bits(), phi_before.to_bits());
        } else {
            walk.applied += 1;
            assert_eq!(search.applied(), applied_before + 1);
            match changed.as_slice() {
                [_] => assert!(search_is_flip(search), "a swap step flipped one vertex"),
                [u, w] => {
                    assert!(!search_is_flip(search));
                    assert_ne!(before[*u], before[*w], "a swap exchanges the groups");
                }
                other => panic!("a step changed {} vertices", other.len()),
            }
            let f = naive_f(graph, &after, ALPHA);
            let improved = f < best_f;
            if improved {
                best = after.clone();
                best_f = f;
                best_step = step;
                walk.incumbent_updates += 1;
            }
            if monotone {
                assert!(
                    search.phi_cur() < phi_before,
                    "step {step}: phi rose from {phi_before} to {} at temperature 0",
                    search.phi_cur()
                );
            }
        }
        let incumbent = search.incumbent();
        assert_eq!(incumbent.partition(), best, "incumbent at step {step}");
        assert_eq!(incumbent.score().to_bits(), best_f.to_bits());
        assert_eq!(incumbent.step(), best_step);
        assert_close(
            search.phi_cur(),
            naive(&after, &best, best_f),
            tolerance,
            &format!("phi_cur at step {step}"),
        );
        assert_state_consistent(graph, search.state());
        consistent(search.potential(), search.state(), search.incumbent());
        if step % probe_every == 0 || step == steps {
            let (state, potential) = search.parts_mut();
            check_candidates(
                graph,
                ALPHA,
                state,
                potential,
                &|y| naive(y, &best, best_f),
                snapshot,
                tolerance,
                &mut rng,
            );
        }
    }
    walk
}

/// Whether the search proposes flips (its partition sizes may change).
fn search_is_flip<P: Potential>(search: &SaSearch<'_, P>) -> bool {
    search.neighborhood() == Neighborhood::Flip
}

/// The final and the incumbent partition of a search run for `steps` steps.
fn run_partitions<P: Potential>(
    graph: &Graph,
    neighborhood: Neighborhood,
    seed: u64,
    temperature: f64,
    potential: P,
    steps: u64,
) -> (Vec<bool>, Vec<bool>, u64) {
    let context = context(graph, neighborhood, seed, steps);
    let mut search = SaSearch::new(&context, temperature, potential).unwrap();
    search.advance(steps);
    (
        search.state().partition().to_vec(),
        search.incumbent().partition().to_vec(),
        search.applied(),
    )
}
