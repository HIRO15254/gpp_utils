//! Smoothing pilot v1: nonlinear and instance-level smoothing of the search
//! landscape, compared in one harness.
//!
//! The binding specification is
//! `experiments_sa_eo/smoothing_pilot_v1/SPEC.md`. The pilot reads the crate's
//! graphs, partition state and best-improvement descent but changes nothing
//! in `crate::solvers`, the condition IDs or the stored data. Its results are
//! pilot quality and are never mixed with baseline runs; graphs, initial
//! partitions, step counts, checkpoints and the basin definition are those of
//! the baseline.
//!
//! Layout:
//!
//! - [`spec`]: the TOML specification, the smoother parameters and the
//!   expansion into jobs.
//! - [`harness`]: what every solver of the pilot shares — the job context
//!   (initial partition, RNG derivation), the incumbent, the checkpoint
//!   measurement with the real-objective basins and the measured series.
//! - `potential`: the search objectives Φ of SA (`none`, `softmin`,
//!   `twohop`, `refpull`, `stun`).
//! - [`sa`]: the SA loop over any of them.
//! - `uniform`: the SA loop of the step-dependent objectives (`uniform`,
//!   `cool`, `geocool`).
//! - `tcycle`: thermal cycling, a search of its own selected as a smoother.
//! - [`runner`]: job keys, the JSONL record, parallel execution and resume.
//!
//! A second solver implements [`harness::Search`], adds a variant to
//! [`spec::SolverJob`] (its serialized form is the solver part of the record
//! and its `key_part` the solver part of the job key), expands its jobs in
//! [`spec::PilotSpec::jobs`] and is dispatched in `runner::run_job`.

pub mod harness;
mod potential;
pub mod runner;
pub mod sa;
pub mod spec;
mod tcycle;
mod uniform;

#[cfg(test)]
mod tests;
