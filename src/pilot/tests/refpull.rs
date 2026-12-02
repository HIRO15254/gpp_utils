//! `refpull` against explicit Hamming distances (SPEC 4.3).

use super::super::potential::{Plain, Potential, Refpull};
use super::super::sa::SaSearch;
use super::{
    ALPHA, Walk, assert_close, check_candidates, check_trajectory, context, naive_f, neighborhoods,
    random_partition, run_partitions, small_graphs,
};
use crate::graph_partition::{Graph, PartitionState};
use rand::Rng;
use rand_mt::Mt19937GenRand64;
use std::cell::Cell;

const TOLERANCE: f64 = 1e-12;

/// The number of vertices on different sides in `x` and `reference`.
fn naive_hamming(x: &[bool], reference: &[bool]) -> usize {
    x.iter().zip(reference).filter(|(a, b)| a != b).count()
}

/// `f(x) + gamma * min(h, n - h)`.
fn naive_refpull(graph: &Graph, x: &[bool], reference: &[bool], alpha: f64, gamma: f64) -> f64 {
    let h = naive_hamming(x, reference);
    naive_f(graph, x, alpha) + gamma * h.min(x.len() - h) as f64
}

fn tracked(potential: &Refpull) -> Vec<i64> {
    vec![potential.hamming()]
}

/// Away from the reference, without any incumbent update: flipping every
/// vertex in turn takes `h` from 0 to `n` (through `min(h, n - h)`), and
/// random swaps move it by -2, 0 or +2. Φ, `h` and every candidate equal the
/// explicit computation at every state.
#[test]
fn refpull_matches_explicit_distances_for_a_fixed_reference() {
    let mut rng = Mt19937GenRand64::new(59);
    for (name, graph) in small_graphs() {
        let n = graph.node_count();
        for gamma in [0.0, 0.02, 1.5] {
            let reference = random_partition(n, n.is_multiple_of(2), &mut rng);
            let mut state = PartitionState::new(&graph, reference.clone()).unwrap();
            let mut potential = Refpull::new(&graph, gamma).unwrap();
            let phi = potential.attach(&graph, &state, ALPHA);
            assert_eq!(phi.to_bits(), naive_f(&graph, &reference, ALPHA).to_bits());
            let naive = |y: &[bool]| naive_refpull(&graph, y, &reference, ALPHA, gamma);

            // Flips: h = 1, 2, ..., n.
            for v in 0..n {
                let candidate = potential.try_flip(&graph, &state, ALPHA, v);
                potential.accept_flip(&graph, &mut state, v);
                assert_eq!(potential.hamming(), v as i64 + 1, "{name}");
                assert_close(candidate.phi, naive(state.partition()), TOLERANCE, name);
                if v % 7 == 0 || v + 1 == n {
                    check_candidates(
                        &graph,
                        ALPHA,
                        &mut state,
                        &mut potential,
                        &naive,
                        &tracked,
                        TOLERANCE,
                        &mut rng,
                    );
                }
            }
            // The complement of the reference is at distance 0.
            assert_close(
                naive(state.partition()),
                naive_f(&graph, state.partition(), ALPHA),
                TOLERANCE,
                name,
            );

            // Swaps from the complement.
            let mut changes = [0u32; 3];
            for round in 0..200 {
                let side_a: Vec<usize> = (0..n).filter(|&v| state.partition()[v]).collect();
                let side_b: Vec<usize> = (0..n).filter(|&v| !state.partition()[v]).collect();
                if side_a.is_empty() || side_b.is_empty() {
                    break;
                }
                let a = side_a[rng.gen_range(0..side_a.len())];
                let b = side_b[rng.gen_range(0..side_b.len())];
                let before = potential.hamming();
                let candidate = potential.try_swap(&graph, &mut state, ALPHA, a, b);
                potential.accept_swap(&graph, &mut state, a, b);
                let h = naive_hamming(state.partition(), &reference) as i64;
                assert_eq!(potential.hamming(), h, "{name}");
                changes[((h - before) / 2 + 1) as usize] += 1;
                assert_close(candidate.phi, naive(state.partition()), TOLERANCE, name);
                if round % 50 == 0 {
                    check_candidates(
                        &graph,
                        ALPHA,
                        &mut state,
                        &mut potential,
                        &naive,
                        &tracked,
                        TOLERANCE,
                        &mut rng,
                    );
                }
            }
            if n.is_multiple_of(2) {
                assert!(
                    changes.iter().all(|&count| count > 0),
                    "{name}: swap changes of h by -2, 0, +2 seen {changes:?} times"
                );
            }
        }
    }
}

/// Along SA trajectories that cross many incumbent updates: after every step
/// `phi_cur` is the explicit Φ against the incumbent tracked independently
/// by the test, `h` is the explicit distance, and the reference is the
/// incumbent.
#[test]
fn refpull_follows_the_incumbent_along_sa_trajectories() {
    let mut total = Walk::default();
    for (name, graph) in small_graphs() {
        for neighborhood in neighborhoods(&graph) {
            for (seed, gamma, temperature) in [(0u64, 0.02, 1.0), (1, 0.5, 2.0), (2, 0.1, 0.0)] {
                let steps = 1500;
                let context = context(&graph, neighborhood, seed, steps);
                let potential = Refpull::new(&graph, gamma).unwrap();
                let mut search = SaSearch::new(&context, temperature, potential).unwrap();
                let farthest = Cell::new(0);
                let walk = check_trajectory(
                    &graph,
                    &mut search,
                    steps,
                    500,
                    false,
                    &|x, reference, _| naive_refpull(&graph, x, reference, ALPHA, gamma),
                    &tracked,
                    &|potential, state, incumbent| {
                        let h = naive_hamming(state.partition(), incumbent.partition()) as i64;
                        assert_eq!(potential.hamming(), h);
                        farthest.set(farthest.get().max(h));
                    },
                    TOLERANCE,
                );
                let label = format!("{name} {neighborhood:?} gamma {gamma} T {temperature}");
                assert!(walk.incumbent_updates >= 2, "{label}: {walk:?}");
                if temperature > 0.0 {
                    assert!(
                        walk.applied >= 30 && walk.rejected >= 30,
                        "{label}: {walk:?}"
                    );
                    assert!(farthest.get() >= 4, "{label} stayed at the reference");
                }
                total.add(&walk);
            }
        }
    }
    assert!(
        total.applied >= 5000 && total.rejected >= 5000 && total.incumbent_updates >= 300,
        "{total:?}"
    );
}

/// `gamma = 0` adds nothing: the trajectory of `none`.
#[test]
fn refpull_with_gamma_zero_is_none() {
    for (name, graph) in small_graphs() {
        for neighborhood in neighborhoods(&graph) {
            let steps = 3000;
            let plain = run_partitions(&graph, neighborhood, 4, 0.5, Plain, steps);
            let pulled = run_partitions(
                &graph,
                neighborhood,
                4,
                0.5,
                Refpull::new(&graph, 0.0).unwrap(),
                steps,
            );
            assert_eq!(plain, pulled, "{name} {neighborhood:?}");
        }
    }
}

#[test]
fn refpull_rejects_invalid_gamma() {
    let graph = super::mixed_graph();
    for gamma in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(Refpull::new(&graph, gamma).is_err(), "gamma {gamma}");
    }
}
