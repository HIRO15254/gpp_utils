//! `stun` against the explicit transform (SPEC 4.4).

use super::super::harness::Search;
use super::super::potential::{Plain, Potential, Stun};
use super::super::sa::SaSearch;
use super::{
    ALPHA, Walk, assert_close, check_candidates, check_trajectory, context, naive_f, neighborhoods,
    run_partitions, small_graphs,
};
use crate::experiment::config::{GraphKind, Neighborhood};
use crate::graph_partition::PartitionState;
use rand_mt::Mt19937GenRand64;

const TOLERANCE: f64 = 1e-12;

/// `1 - exp(-g * (f - f0))`.
fn naive_stun(f: f64, f0: f64, g: f64) -> f64 {
    1.0 - (-g * (f - f0)).exp()
}

/// Along SA trajectories: after every step `phi_cur` is the transform of the
/// explicit real score against the explicit incumbent score (0 right after
/// an incumbent update), and all candidates agree in the middle of the run.
#[test]
fn stun_matches_the_explicit_transform_along_sa_trajectories() {
    let mut total = Walk::default();
    for (name, graph) in small_graphs() {
        for neighborhood in neighborhoods(&graph) {
            for (seed, g, temperature) in [(0u64, 0.05, 1.0), (1, 0.5, 2.0), (2, 0.01, 0.0)] {
                let steps = 1500;
                let context = context(&graph, neighborhood, seed, steps);
                let mut search =
                    SaSearch::new(&context, temperature, Stun::new(g).unwrap()).unwrap();
                assert_eq!(search.phi_cur(), 0.0);
                let walk = check_trajectory(
                    &graph,
                    &mut search,
                    steps,
                    500,
                    false,
                    &|x, _, best_f| naive_stun(naive_f(&graph, x, ALPHA), best_f, g),
                    &|_| Vec::new(),
                    &|_, _, _| {},
                    TOLERANCE,
                );
                let label = format!("{name} {neighborhood:?} g {g} T {temperature}");
                assert!(walk.incumbent_updates >= 2, "{label}: {walk:?}");
                total.add(&walk);
                // Φ is 0 exactly when the current solution has the
                // incumbent's score.
                let at_floor = naive_f(&graph, search.state().partition(), ALPHA)
                    == search.incumbent().score();
                assert_eq!(search.phi_cur() == 0.0, at_floor, "{label}");
            }
        }
    }
    assert!(
        total.applied >= 5000 && total.rejected >= 5000 && total.incumbent_updates >= 300,
        "{total:?}"
    );
}

/// Candidates below the floor have negative Φ and candidates above it lie in
/// `(0, 1)`: checked directly, with the floor set by an incumbent update.
#[test]
fn stun_scores_candidates_around_the_floor() {
    let mut rng = Mt19937GenRand64::new(61);
    for (_, graph) in small_graphs() {
        let n = graph.node_count();
        let x = super::random_partition(n, false, &mut rng);
        let mut state = PartitionState::new(&graph, x.clone()).unwrap();
        let g = 0.2;
        let mut potential = Stun::new(g).unwrap();
        assert_eq!(potential.attach(&graph, &state, ALPHA), 0.0);
        let f0 = naive_f(&graph, &x, ALPHA);
        check_candidates(
            &graph,
            ALPHA,
            &mut state,
            &mut potential,
            &|y| naive_stun(naive_f(&graph, y, ALPHA), f0, g),
            &|_| Vec::new(),
            TOLERANCE,
            &mut rng,
        );
        let mut signs = [0u32; 2];
        for v in 0..n {
            let candidate = potential.try_flip(&graph, &state, ALPHA, v);
            if candidate.real < f0 {
                assert!(candidate.phi < 0.0);
                signs[0] += 1;
            } else if candidate.real > f0 {
                assert!(candidate.phi > 0.0 && candidate.phi < 1.0);
                signs[1] += 1;
            }
        }
        assert!(signs[0] > 0 && signs[1] > 0, "{signs:?}");
        // A new floor: Φ of the new incumbent is 0.
        let lower = f0 - 3.0;
        assert_eq!(potential.rebase(&state, lower), Some(0.0));
        let candidate = potential.try_flip(&graph, &state, ALPHA, 0);
        assert_close(
            candidate.phi,
            naive_stun(candidate.real, lower, g),
            TOLERANCE,
            "after rebase",
        );
    }
}

/// The Metropolis rule uses `g * T`; the configured `T = 0` stays 0.
#[test]
fn stun_scales_the_acceptance_temperature() {
    let stun = Stun::new(0.05).unwrap();
    assert_eq!(stun.acceptance_temperature(2.0), 0.05 * 2.0);
    assert_eq!(stun.acceptance_temperature(0.0), 0.0);
    assert_eq!(Plain.acceptance_temperature(2.0), 2.0);
    for g in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(Stun::new(g).is_err(), "g {g}");
    }
}

/// `g = 1e-9`: Φ is `g * (f - f0)` up to a relative 1e-7 and the acceptance
/// temperature is `g * T`, so on the common select stream the accepted moves
/// are those of `none` and the partitions coincide over a short trajectory.
#[test]
fn stun_with_tiny_g_follows_none() {
    let graphs = [
        (
            "random 124/10",
            super::generated(GraphKind::Random, 124, 10.0, 0),
        ),
        (
            "geometric 60/8",
            super::generated(GraphKind::Geometric, 60, 8.0, 5),
        ),
    ];
    let mut applied = 0;
    for (name, graph) in &graphs {
        for neighborhood in [Neighborhood::Flip, Neighborhood::Swap] {
            for temperature in [0.0, 0.31622776601683794, 3.0] {
                for seed in [0u64, 1] {
                    let steps = 5000;
                    let plain =
                        run_partitions(graph, neighborhood, seed, temperature, Plain, steps);
                    let tunneled = run_partitions(
                        graph,
                        neighborhood,
                        seed,
                        temperature,
                        Stun::new(1e-9).unwrap(),
                        steps,
                    );
                    let label = format!("{name} {neighborhood:?} T {temperature} seed {seed}");
                    assert_eq!(plain, tunneled, "{label}");
                    applied += plain.2;
                }
            }
        }
    }
    assert!(applied >= 15_000, "only {applied} applied moves");
}
