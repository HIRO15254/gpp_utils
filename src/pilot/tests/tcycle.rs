//! `tcycle`: thermal cycling (Flip only).

use super::super::harness::Search;
use super::super::tcycle::TcycleSearch;
use super::{ALPHA, context, naive_f, small_graphs};
use crate::experiment::config::Neighborhood;

/// No single Flip lowers the explicit score of `x`.
fn is_flip_minimum(graph: &crate::graph_partition::Graph, x: &[bool]) -> bool {
    let f = naive_f(graph, x, ALPHA);
    let mut y = x.to_vec();
    (0..x.len()).all(|v| {
        y[v] = !y[v];
        let g = naive_f(graph, &y, ALPHA);
        y[v] = !y[v];
        g >= f
    })
}

/// Step by step: the real score stays exact, the step count is exact, the
/// anchor never gets worse, and every completed cycle ends on the anchor,
/// which is a Flip local minimum.
#[test]
fn tcycle_keeps_a_non_increasing_anchor_of_local_minima() {
    let mut cycles = 0;
    for (name, graph) in small_graphs() {
        for (seed, len, decay, temperature) in [
            (0u64, 50u64, false, 1.0),
            (1, 200, true, 2.0),
            (2, 5, false, 0.5),
        ] {
            let steps = 4000;
            let ctx = context(&graph, Neighborhood::Flip, seed, steps);
            let mut search = TcycleSearch::new(&ctx, temperature, len, decay).unwrap();
            let mut anchor = f64::INFINITY;
            let mut seen = 0;
            for k in 1..=steps {
                search.advance(k);
                let x = search.state().partition();
                let f = naive_f(&graph, x, ALPHA);
                assert!((f - search.real_cur()).abs() < 1e-9, "{name}: score drift");
                assert!(search.incumbent().score() <= f + 1e-9, "{name}: incumbent");
                assert!(search.anchor_score() <= anchor, "{name}: anchor got worse");
                anchor = search.anchor_score();
                if search.cycles() > seen {
                    seen = search.cycles();
                    assert_eq!(search.real_cur(), search.anchor_score(), "{name}");
                    assert!(is_flip_minimum(&graph, x), "{name}: not a local minimum");
                }
            }
            assert!(seen >= 2, "{name} len {len}: only {seen} cycles");
            cycles += seen;
        }
    }
    assert!(cycles >= 100, "{cycles}");
}

#[test]
fn tcycle_rejects_swap_and_zero_len() {
    let (_, graph) = small_graphs().remove(0);
    let ctx = context(&graph, Neighborhood::Swap, 0, 10);
    assert!(TcycleSearch::new(&ctx, 1.0, 10, false).is_err());
    let ctx = context(&graph, Neighborhood::Flip, 0, 10);
    assert!(TcycleSearch::new(&ctx, 1.0, 0, false).is_err());
}
