//! `none` reproduces the main engine (SPEC sections 3 and 5): the same final
//! and incumbent partitions as `run_one`, and the same basin values.

use super::super::harness::{Search, run_measured};
use super::super::potential::Plain;
use super::super::sa::SaSearch;
use super::super::spec::temperature_from_theta;
use super::{context, generated, graph_spec};
use crate::experiment::config::{
    BasinMode, Budget, Condition, GraphKind, Measurement, Neighborhood, Schedule, SmoothingSpec,
    SolverSpec,
};
use crate::experiment::result::RunResult;
use crate::experiment::runner::run_one;
use crate::fitness::FitnessRegistry;
use crate::graph_partition::Graph;
use crate::optimization::CancellationToken;

/// The baseline measurement: logarithmic checkpoints, the real basin of the
/// current solution and of the incumbent, 10^4 basin steps.
fn baseline_run(
    graph: &Graph,
    kind: GraphKind,
    degree: f64,
    neighborhood: Neighborhood,
    temperature: f64,
    seed: u64,
    max_steps: u64,
) -> RunResult {
    let condition = Condition {
        graph: graph_spec(kind, graph.node_count(), degree, 0),
        neighborhood,
        alpha: super::ALPHA,
        solver: SolverSpec::Sa {
            temperature,
            smoothing: SmoothingSpec::None,
        },
        budget: Budget { max_steps },
        measurement: Measurement {
            schedule: Schedule::Logarithmic,
            steps: vec![],
            basin: BasinMode::Real,
            max_basin_steps: 10_000,
            diagnostics: true,
            best_basin: true,
        },
    };
    run_one(
        graph,
        &condition,
        seed,
        &CancellationToken::new(),
        &FitnessRegistry::default_registry(),
    )
    .unwrap()
}

/// Final partition, incumbent partition and step, applied moves, and at
/// every checkpoint the scores and both basin values (bits) equal those of
/// `run_one` on the same graph, neighborhood, temperature and seed.
#[test]
fn none_reproduces_run_one() {
    let (_, warm) = temperature_from_theta(-0.5);
    let cases = [
        (GraphKind::Random, 124, 10.0, 100_000u64),
        (GraphKind::Geometric, 124, 5.0, 30_000),
        (GraphKind::Random, 60, 5.0, 10_000),
    ];
    let mut checked = 0;
    let mut applied = 0;
    for (kind, n, degree, max_steps) in cases {
        let graph = generated(kind, n, degree, 0);
        for neighborhood in [Neighborhood::Flip, Neighborhood::Swap] {
            for temperature in [0.0, warm, 2.0] {
                for seed in [0u64, 7] {
                    let expected = baseline_run(
                        &graph,
                        kind,
                        degree,
                        neighborhood,
                        temperature,
                        seed,
                        max_steps,
                    );
                    let context = context(&graph, neighborhood, seed, max_steps);
                    let mut search = SaSearch::new(&context, temperature, Plain).unwrap();
                    let series = run_measured(&context, &mut search).unwrap();
                    let label =
                        format!("{kind:?} n={n} {neighborhood:?} T={temperature} seed={seed}");

                    assert_eq!(
                        search.state().partition(),
                        expected.partitions[expected.final_solution.0],
                        "final partition: {label}"
                    );
                    assert_eq!(
                        search.incumbent().partition(),
                        expected.partitions[expected.best_solution.0],
                        "incumbent partition: {label}"
                    );
                    assert_eq!(search.incumbent().step(), expected.best_step, "{label}");
                    let diagnostics = expected.diagnostics.as_ref().unwrap();
                    assert_eq!(search.applied(), diagnostics.applied_moves, "{label}");
                    applied += search.applied();

                    assert_eq!(series.steps.len(), expected.records.len(), "{label}");
                    for (i, record) in expected.records.iter().enumerate() {
                        let at = format!("{label} step {}", record.step);
                        assert_eq!(series.steps[i], record.step, "{at}");
                        let current = &expected.partitions[record.current_solution.0];
                        let best = &expected.partitions[record.best_solution.0];
                        let f_cur = graph.score(current, super::ALPHA);
                        assert_eq!(series.f_cur[i].to_bits(), f_cur.to_bits(), "{at}");
                        assert_eq!(series.phi_cur[i].to_bits(), f_cur.to_bits(), "{at}");
                        assert_eq!(
                            series.f_best[i].to_bits(),
                            graph.score(best, super::ALPHA).to_bits(),
                            "{at}"
                        );
                        assert_eq!(
                            series.basin_cur[i].to_bits(),
                            record.basin_real.as_ref().unwrap().real.to_bits(),
                            "basin of the current solution: {at}"
                        );
                        assert_eq!(
                            series.basin_best[i].to_bits(),
                            record.basin_best.as_ref().unwrap().real.to_bits(),
                            "basin of the incumbent: {at}"
                        );
                        let size_a = current.iter().filter(|&&side| side).count();
                        assert_eq!(
                            series.size_diff[i],
                            size_a.abs_diff(current.len() - size_a) as u64,
                            "{at}"
                        );
                    }
                    assert_eq!(*series.applied.last().unwrap(), search.applied());
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 36);
    assert!(applied >= 100_000, "only {applied} applied moves");
}

/// The checkpoints are the 56 logarithmic points of the baseline.
#[test]
fn checkpoints_are_the_baseline_schedule() {
    let graph = generated(GraphKind::Random, 30, 3.0, 1);
    let max_steps = 1_000_000;
    let context = context(&graph, Neighborhood::Flip, 0, max_steps);
    let measurer = super::super::harness::Measurer::new(&context);
    assert_eq!(measurer.next_checkpoint(), Some(0));
    let mut expected = vec![0u64];
    let mut scale = 1u64;
    while scale <= max_steps {
        expected.extend(
            (1..=9)
                .map(|digit| digit * scale)
                .filter(|&x| x <= max_steps),
        );
        scale *= 10;
    }
    assert_eq!(expected.len(), 56);
    let short = context_steps(&graph, 30);
    assert_eq!(short, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30]);
    let long = context_steps(&graph, max_steps);
    assert_eq!(long, expected);
}

/// The recorded steps of a `none` run of `max_steps` steps at temperature 0.
fn context_steps(graph: &Graph, max_steps: u64) -> Vec<u64> {
    let context = context(graph, Neighborhood::Flip, 0, max_steps);
    let mut search = SaSearch::new(&context, 0.0, Plain).unwrap();
    run_measured(&context, &mut search).unwrap().steps
}
