//! `uniform` and `cool` against the all-pairs definition (SPEC 4.5, 4.6).

use super::super::harness::{Search, run_measured};
use super::super::potential::Plain;
use super::super::sa::SaSearch;
use super::super::spec::{PilotSpec, Smoother};
use super::super::uniform::{Terms, UniformSearch, geometric_lams, scaled_delta};
use super::{
    ALPHA, context, generated, naive_balance, neighborhoods, random_partition, small_graphs,
};
use crate::experiment::config::{GraphKind, Neighborhood};
use crate::graph_partition::Graph;
use rand::Rng;
use rand_mt::Mt19937GenRand64;
use std::collections::HashSet;

/// `Σ w(i, j)` over the pairs split by `x`, with `w = 1 - lam / 2` on an edge
/// and `lam / 2` on a non-edge, plus `alpha * d^2`.
fn naive_uniform(graph: &Graph, x: &[bool], lam: f64) -> f64 {
    let edges: HashSet<[usize; 2]> = graph.edges().iter().copied().collect();
    let mut total = 0.0;
    for a in 0..x.len() {
        for b in a + 1..x.len() {
            if x[a] != x[b] {
                total += if edges.contains(&[a, b]) {
                    1.0 - lam / 2.0
                } else {
                    lam / 2.0
                };
            }
        }
    }
    let d = naive_balance(x);
    total + ALPHA * d * d
}

fn naive_f(graph: &Graph, x: &[bool]) -> f64 {
    naive_uniform(graph, x, 0.0)
}

#[test]
fn scaled_delta_matches_the_all_pairs_scores() {
    let mut rng = Mt19937GenRand64::new(11);
    let mut checked = 0;
    for (name, graph) in small_graphs() {
        let n = graph.node_count();
        for lam in [0.0, 0.2, 0.39, 0.8, 1.0] {
            for trial in 0..40 {
                let balanced = trial % 2 == 0 && n.is_multiple_of(2);
                let x = random_partition(n, balanced, &mut rng);
                let mut y = x.clone();
                if balanced {
                    // A swap: one vertex of each group.
                    let a = (0..n)
                        .filter(|&v| x[v])
                        .nth(rng.gen_range(0..n / 2))
                        .unwrap();
                    let b = (0..n)
                        .filter(|&v| !x[v])
                        .nth(rng.gen_range(0..n / 2))
                        .unwrap();
                    y[a] = false;
                    y[b] = true;
                } else {
                    let v = rng.gen_range(0..n);
                    y[v] = !y[v];
                }
                let (dx, dy) = (naive_balance(&x) as i64, naive_balance(&y) as i64);
                let (fx, fy) = (naive_f(&graph, &x), naive_f(&graph, &y));
                let all = scaled_delta(Terms::All, lam, ALPHA, fx, fy, dx, dy);
                let expected = naive_uniform(&graph, &y, lam) - naive_uniform(&graph, &x, lam);
                assert!(
                    (all - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
                    "{name} lam {lam}: {all} vs {expected}"
                );
                let cool = scaled_delta(Terms::Temperature, lam, ALPHA, fx, fy, dx, dy);
                assert_eq!(cool, (1.0 - lam) * (fy - fx), "{name} lam {lam}");
                if balanced {
                    // The size difference is fixed: only the cut scale is left.
                    assert_eq!(all, cool, "{name} lam {lam}");
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 1000);
}

#[test]
fn lam0_zero_reproduces_none() {
    let graphs = [
        generated(GraphKind::Random, 124, 10.0, 0),
        generated(GraphKind::Geometric, 60, 8.0, 5),
    ];
    for graph in &graphs {
        for neighborhood in neighborhoods(graph) {
            for temperature in [0.0, 0.31622776601683794, 3.0] {
                for seed in [0u64, 1] {
                    let context = context(graph, neighborhood, seed, 5000);
                    let mut plain = SaSearch::new(&context, temperature, Plain).unwrap();
                    let expected = run_measured(&context, &mut plain).unwrap();
                    for terms in [Terms::All, Terms::Temperature] {
                        let mut search =
                            UniformSearch::new(&context, temperature, terms, 0.0).unwrap();
                        let series = run_measured(&context, &mut search).unwrap();
                        assert_eq!(
                            series, expected,
                            "{neighborhood:?} T {temperature} {terms:?}"
                        );
                        assert_eq!(search.state().partition(), plain.state().partition());
                        assert_eq!(
                            search.incumbent().partition(),
                            plain.incumbent().partition()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_is_cool_under_swap_and_differs_under_flip() {
    let graph = generated(GraphKind::Geometric, 60, 8.0, 5);
    for (neighborhood, same) in [(Neighborhood::Swap, true), (Neighborhood::Flip, false)] {
        let context = context(&graph, neighborhood, 3, 20_000);
        let mut all = UniformSearch::new(&context, 1.5, Terms::All, 0.39).unwrap();
        let mut cool = UniformSearch::new(&context, 1.5, Terms::Temperature, 0.39).unwrap();
        let a = run_measured(&context, &mut all).unwrap();
        let b = run_measured(&context, &mut cool).unwrap();
        if same {
            assert_eq!(a, b, "{neighborhood:?}");
        } else {
            assert_ne!(a, b, "{neighborhood:?}");
        }
        assert!(a.applied.last().unwrap() > &1000, "{neighborhood:?}");
    }
}

#[test]
fn lam_falls_linearly_to_zero() {
    let graph = generated(GraphKind::Random, 30, 3.0, 1);
    let context = context(&graph, Neighborhood::Flip, 0, 1000);
    let mut search = UniformSearch::new(&context, 1.0, Terms::All, 0.4).unwrap();
    assert_eq!(search.lam(), 0.4);
    search.advance(500);
    assert_eq!(search.lam(), 0.4 * 0.5);
    search.advance(1000);
    assert_eq!(search.lam(), 0.0);
}

#[test]
fn lam0_is_validated_and_parsed() {
    for lam0 in [-0.1, 1.5, f64::NAN] {
        assert!(Smoother::Uniform { lam0 }.validate().is_err(), "{lam0}");
        assert!(Smoother::Cool { lam0 }.validate().is_err(), "{lam0}");
    }
    let spec = PilotSpec::parse(
        r#"
alpha = 0.05
max_steps = 100
run_seeds = [0]
neighborhoods = ["flip"]
thetas = [0.0]

[[graphs]]
kind = "random"
node_count = 30
expected_degree = 3.0
seed = 1

[[smoothers]]
kind = "uniform"
lam0 = 0.39

[[smoothers]]
kind = "cool"
lam0 = 0.39
"#,
    )
    .unwrap();
    assert_eq!(
        spec.smoothers,
        [
            Smoother::Uniform { lam0: 0.39 },
            Smoother::Cool { lam0: 0.39 }
        ]
    );
    assert_eq!(spec.jobs().unwrap().len(), 2);
}

#[test]
fn geocool_ratio_one_reproduces_none() {
    let graph = generated(GraphKind::Geometric, 60, 8.0, 5);
    for temperature in [0.0, 0.31622776601683794, 3.0] {
        for seed in [0u64, 1] {
            let context = context(&graph, Neighborhood::Flip, seed, 5000);
            let mut plain = SaSearch::new(&context, temperature, Plain).unwrap();
            let expected = run_measured(&context, &mut plain).unwrap();
            let mut search = UniformSearch::geometric(&context, temperature, 1.0, 100).unwrap();
            let series = run_measured(&context, &mut search).unwrap();
            assert_eq!(series, expected, "T {temperature}");
            assert_eq!(
                search.incumbent().partition(),
                plain.incumbent().partition()
            );
        }
    }
}

#[test]
fn geocool_is_deterministic_and_cools() {
    let graph = generated(GraphKind::Geometric, 60, 8.0, 5);
    let context = context(&graph, Neighborhood::Flip, 2, 20_000);
    let run = || {
        let mut s = UniformSearch::geometric(&context, 1.5, 10.0, 100).unwrap();
        run_measured(&context, &mut s).unwrap()
    };
    let a = run();
    assert_eq!(a, run());
    let mut plain = SaSearch::new(&context, 1.5, Plain).unwrap();
    assert_ne!(a, run_measured(&context, &mut plain).unwrap());
}

#[test]
fn geocool_stages_fall_geometrically_to_the_job_temperature() {
    let lams = geometric_lams(10.0, 5);
    // Effective temperature T / (1 - lam_k): 10, 10^0.75, ..., 1 times T.
    for (k, lam) in lams.iter().enumerate() {
        let expected = 10f64.powf(1.0 - k as f64 / 4.0);
        assert!((1.0 / (1.0 - lam) - expected).abs() < 1e-12, "stage {k}");
    }
    assert_eq!(*lams.last().unwrap(), 0.0);
    let graph = generated(GraphKind::Random, 30, 3.0, 1);
    let context = context(&graph, Neighborhood::Flip, 0, 1000);
    let mut search = UniformSearch::geometric(&context, 1.0, 10.0, 5).unwrap();
    assert_eq!(search.lam(), lams[0]);
    search.advance(199);
    assert_eq!(search.lam(), lams[0]);
    search.advance(200);
    assert_eq!(search.lam(), lams[1]);
    search.advance(1000);
    assert_eq!(search.lam(), 0.0);
}

#[test]
fn geocool_is_validated_and_parsed() {
    for (ratio, stages) in [(0.5, 100), (f64::NAN, 100), (10.0, 1)] {
        assert!(
            Smoother::Geocool { ratio, stages }.validate().is_err(),
            "{ratio} {stages}"
        );
    }
    let spec = PilotSpec::parse(
        r#"
alpha = 0.05
max_steps = 100
run_seeds = [0]
neighborhoods = ["flip"]
thetas = [0.0]

[[graphs]]
kind = "random"
node_count = 30
expected_degree = 3.0
seed = 1

[[smoothers]]
kind = "geocool"
ratio = 10.0
stages = 100
"#,
    )
    .unwrap();
    assert_eq!(
        spec.smoothers,
        [Smoother::Geocool {
            ratio: 10.0,
            stages: 100
        }]
    );
}
