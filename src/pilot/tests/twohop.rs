//! `twohop` against an explicit 2-hop matrix (SPEC 4.2).

use super::super::harness::Search;
use super::super::potential::{Plain, Potential, Twohop, kappa2};
use super::super::sa::SaSearch;
use super::{
    ALPHA, Walk, assert_close, check_candidates, check_trajectory, context, naive_balance,
    naive_cut, naive_f, neighborhoods, random_partition, run_partitions, small_graphs,
};
use crate::graph_partition::{Graph, PartitionState};
use rand_mt::Mt19937GenRand64;

const LAMS: [f64; 4] = [0.0, 0.3, 0.75, 1.0];
const TOLERANCE: f64 = 1e-12;

/// `P2[i][j]`: the number of common neighbors of `i != j`, as the
/// off-diagonal of the squared adjacency matrix.
fn two_hop_matrix(graph: &Graph) -> Vec<Vec<u64>> {
    let n = graph.node_count();
    let mut adjacent = vec![vec![0u64; n]; n];
    for &[a, b] in graph.edges() {
        adjacent[a][b] = 1;
        adjacent[b][a] = 1;
    }
    let mut p2 = vec![vec![0u64; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                p2[i][j] = (0..n).map(|k| adjacent[i][k] * adjacent[k][j]).sum();
            }
        }
    }
    p2
}

/// `Σ_{i<j} P2[i][j] * [x_i != x_j]`.
fn naive_cut_p2(p2: &[Vec<u64>], x: &[bool]) -> u64 {
    let n = x.len();
    let mut cut = 0;
    for i in 0..n {
        for j in i + 1..n {
            if x[i] != x[j] {
                cut += p2[i][j];
            }
        }
    }
    cut
}

/// `m / Σ_{i<j} P2[i][j]`.
fn naive_kappa2(graph: &Graph, p2: &[Vec<u64>]) -> f64 {
    let n = graph.node_count();
    let total: u64 = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .map(|(i, j)| p2[i][j])
        .sum();
    graph.edges().len() as f64 / total as f64
}

/// `(1 - lam) * cut_G + lam * kappa2 * cut_P2 + alpha * d^2`.
fn naive_twohop(graph: &Graph, p2: &[Vec<u64>], x: &[bool], alpha: f64, lam: f64) -> f64 {
    let d = naive_balance(x);
    (1.0 - lam) * naive_cut(graph, x)
        + lam * naive_kappa2(graph, p2) * naive_cut_p2(p2, x) as f64
        + alpha * d * d
}

fn tracked(potential: &Twohop) -> Vec<i64> {
    vec![potential.cut_p2()]
}

/// Φ and the Φ of every Flip and Swap candidate (the Flip and Swap
/// differences) equal the explicit matrix at random states, on graphs with
/// isolated and degree-1 vertices.
#[test]
fn twohop_matches_the_explicit_two_hop_matrix_at_random_states() {
    let mut rng = Mt19937GenRand64::new(43);
    // Vertices of degree 0 and 1 are outside the 2-hop graph.
    let low_degree = |degree: usize| {
        small_graphs()
            .iter()
            .filter(|(_, graph)| (0..graph.node_count()).any(|v| graph.degree(v) == degree))
            .count()
    };
    assert!(low_degree(0) >= 2 && low_degree(1) >= 2);
    for (name, graph) in small_graphs() {
        let n = graph.node_count();
        let p2 = two_hop_matrix(&graph);
        assert_close(
            kappa2(&graph).unwrap(),
            naive_kappa2(&graph, &p2),
            TOLERANCE,
            name,
        );
        for lam in LAMS {
            for balanced in [false, true] {
                let partition = random_partition(n, balanced, &mut rng);
                let mut state = PartitionState::new(&graph, partition.clone()).unwrap();
                let mut potential = Twohop::new(&graph, lam).unwrap();
                let phi = potential.attach(&graph, &state, ALPHA);
                assert_close(
                    phi,
                    naive_twohop(&graph, &p2, &partition, ALPHA, lam),
                    TOLERANCE,
                    &format!("{name} lam {lam}"),
                );
                assert_eq!(potential.cut_p2() as u64, naive_cut_p2(&p2, &partition));
                check_candidates(
                    &graph,
                    ALPHA,
                    &mut state,
                    &mut potential,
                    &|y| naive_twohop(&graph, &p2, y, ALPHA, lam),
                    &tracked,
                    TOLERANCE,
                    &mut rng,
                );
            }
        }
    }
}

/// The same along SA trajectories: `phi_cur` and the tracked `cut_P2` after
/// every step, all candidates at states in the middle of the run.
#[test]
fn twohop_matches_the_explicit_two_hop_matrix_along_sa_trajectories() {
    let mut total = Walk::default();
    for (_, graph) in small_graphs() {
        let p2 = two_hop_matrix(&graph);
        for neighborhood in neighborhoods(&graph) {
            for (i, lam) in LAMS.into_iter().enumerate() {
                for temperature in [0.0, 1.5] {
                    let steps = 600;
                    let context = context(&graph, neighborhood, i as u64, steps);
                    let potential = Twohop::new(&graph, lam).unwrap();
                    let mut search = SaSearch::new(&context, temperature, potential).unwrap();
                    let walk = check_trajectory(
                        &graph,
                        &mut search,
                        steps,
                        200,
                        temperature == 0.0,
                        &|x, _, _| naive_twohop(&graph, &p2, x, ALPHA, lam),
                        &tracked,
                        &|potential, state, _| {
                            assert_eq!(
                                potential.cut_p2() as u64,
                                naive_cut_p2(&p2, state.partition())
                            );
                        },
                        TOLERANCE,
                    );
                    total.add(&walk);
                }
            }
        }
    }
    assert!(total.applied >= 5000 && total.rejected >= 5000, "{total:?}");
}

/// `lam = 0` is the real objective: the same values as `none`, hence the
/// same trajectory on the common select stream.
#[test]
fn twohop_with_lam_zero_is_none() {
    let mut applied = 0;
    for (name, graph) in small_graphs() {
        let p2 = two_hop_matrix(&graph);
        let mut rng = Mt19937GenRand64::new(47);
        let x = random_partition(graph.node_count(), false, &mut rng);
        assert_eq!(
            naive_twohop(&graph, &p2, &x, ALPHA, 0.0).to_bits(),
            naive_f(&graph, &x, ALPHA).to_bits()
        );
        for neighborhood in neighborhoods(&graph) {
            let steps = 3000;
            let plain = run_partitions(&graph, neighborhood, 2, 1.0, Plain, steps);
            let smoothed = run_partitions(
                &graph,
                neighborhood,
                2,
                1.0,
                Twohop::new(&graph, 0.0).unwrap(),
                steps,
            );
            assert_eq!(plain, smoothed, "{name} {neighborhood:?}");
            applied += plain.2;
        }
    }
    assert!(applied >= 5000, "only {applied} applied moves");
}

/// `lam = 1` ignores the direct edges: Φ is `kappa2 * cut_P2 + alpha * d^2`.
#[test]
fn twohop_with_lam_one_ignores_direct_edges() {
    let mut rng = Mt19937GenRand64::new(53);
    for (name, graph) in small_graphs() {
        let p2 = two_hop_matrix(&graph);
        let x = random_partition(graph.node_count(), false, &mut rng);
        let state = PartitionState::new(&graph, x.clone()).unwrap();
        let mut potential = Twohop::new(&graph, 1.0).unwrap();
        let d = naive_balance(&x);
        assert_close(
            potential.attach(&graph, &state, ALPHA),
            naive_kappa2(&graph, &p2) * naive_cut_p2(&p2, &x) as f64 + ALPHA * d * d,
            TOLERANCE,
            name,
        );
    }
}

/// A graph whose 2-hop graph is empty (`Σ_k C(deg(k), 2) = 0`) is an error;
/// `lam` outside `[0, 1]` too.
#[test]
fn twohop_rejects_graphs_without_two_hop_pairs_and_invalid_lam() {
    let empty = Graph::from_edges(6, vec![]).unwrap();
    let matching = Graph::from_edges(6, vec![[0, 1], [2, 3], [4, 5]]).unwrap();
    for graph in [&empty, &matching] {
        assert!(kappa2(graph).is_err());
        assert!(Twohop::new(graph, 0.5).is_err());
    }
    let path = Graph::from_edges(3, vec![[0, 1], [1, 2]]).unwrap();
    assert_eq!(kappa2(&path).unwrap(), 2.0);
    for lam in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(Twohop::new(&path, lam).is_err(), "lam {lam}");
    }
}

/// The potential runs through the measured SA loop on a graph with isolated
/// vertices (the incumbent is tracked on the real objective).
#[test]
fn twohop_search_tracks_the_real_incumbent() {
    let graph = super::mixed_graph();
    let context = context(
        &graph,
        crate::experiment::config::Neighborhood::Flip,
        1,
        2000,
    );
    let mut search = SaSearch::new(&context, 0.3, Twohop::new(&graph, 0.5).unwrap()).unwrap();
    search.advance(2000);
    let incumbent = search.incumbent();
    assert_eq!(
        incumbent.score().to_bits(),
        naive_f(&graph, incumbent.partition(), ALPHA).to_bits()
    );
    assert!(incumbent.score() <= naive_f(&graph, search.state().partition(), ALPHA));
}
