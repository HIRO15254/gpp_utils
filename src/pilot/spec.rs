//! The pilot specification (TOML), the smoother parameters and the expansion
//! into jobs.

use crate::error::Result;
use crate::experiment::config::{GraphSpec, Neighborhood};
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

fn default_alpha() -> f64 {
    0.05
}

/// One pilot run: the direct product
/// `graphs × neighborhoods × thetas × smoothers × run_seeds` of SA jobs.
///
/// Exactly one of `thetas` and `temperatures` is given.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PilotSpec {
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    pub max_steps: u64,
    pub run_seeds: Vec<u64>,
    pub neighborhoods: Vec<Neighborhood>,
    /// Logarithmic temperatures; `T = 10^round(theta, 2)`.
    #[serde(default)]
    pub thetas: Vec<f64>,
    /// Temperatures given directly instead of `thetas`.
    #[serde(default)]
    pub temperatures: Vec<f64>,
    pub graphs: Vec<GraphSpec>,
    #[serde(default)]
    pub smoothers: Vec<Smoother>,
}

/// `beta` of [`Smoother::Softmin`]: a positive number or infinity, written
/// `"inf"` (TOML also accepts the bare float `inf`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "BetaRepr", into = "BetaRepr")]
pub struct Beta(pub f64);

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum BetaRepr {
    Number(f64),
    Text(String),
}

impl TryFrom<BetaRepr> for Beta {
    type Error = String;
    fn try_from(value: BetaRepr) -> std::result::Result<Self, String> {
        match value {
            BetaRepr::Number(x) => Ok(Beta(x)),
            BetaRepr::Text(text) if text == "inf" => Ok(Beta(f64::INFINITY)),
            BetaRepr::Text(text) => Err(format!("beta must be a number or \"inf\", got {text:?}")),
        }
    }
}

impl From<Beta> for BetaRepr {
    fn from(beta: Beta) -> Self {
        if beta.0 == f64::INFINITY {
            BetaRepr::Text("inf".into())
        } else {
            BetaRepr::Number(beta.0)
        }
    }
}

/// The search objective Φ of an SA job (SPEC section 4).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Smoother {
    /// `Φ = f`.
    None,
    /// Boltzmann-weighted mean over the Flip ball (local free energy).
    Softmin { beta: Beta },
    /// Cut of the instance `(1 - lam) * A + lam * kappa2 * P2`.
    Twohop { lam: f64 },
    /// `f + gamma * dist(x, incumbent)`.
    Refpull { gamma: f64 },
    /// `1 - exp(-g * (f - f(incumbent)))`.
    Stun { g: f64 },
    /// Every vertex pair scored `1 - lam / 2` (edge) or `lam / 2` (non-edge),
    /// `lam` falling linearly from `lam0` to 0 over the run.
    Uniform { lam0: f64 },
    /// `(1 - lam) * f` with the same `lam`: cooling from `T / (1 - lam0)`.
    Cool { lam0: f64 },
    /// Geometric stepwise cooling: `stages` stages of equal length, stage `k`
    /// at `T * ratio^(1 - k / (stages - 1))`, ending at the job's temperature.
    Geocool { ratio: f64, stages: u64 },
    /// Thermal cycling (Flip only): from the best quenched minimum, `len`
    /// Metropolis steps at the job's temperature (falling linearly to 0 when
    /// `decay`), then a zero-temperature quench; keep the new minimum unless
    /// it is worse. Not a potential: a search of its own (`tcycle.rs`).
    Tcycle { len: u64, decay: bool },
}

impl Smoother {
    /// The parameter ranges of SPEC section 4.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Smoother::None => {}
            Smoother::Softmin { beta } => {
                ensure!(beta.0 > 0.0, "softmin beta must be positive or \"inf\"")
            }
            Smoother::Twohop { lam } => {
                ensure!((0.0..=1.0).contains(&lam), "twohop lam must lie in [0, 1]")
            }
            Smoother::Refpull { gamma } => ensure!(
                gamma.is_finite() && gamma >= 0.0,
                "refpull gamma must be finite and non-negative"
            ),
            Smoother::Stun { g } => {
                ensure!(
                    g.is_finite() && g > 0.0,
                    "stun g must be finite and positive"
                )
            }
            Smoother::Uniform { lam0 } => {
                ensure!(
                    (0.0..=1.0).contains(&lam0),
                    "uniform lam0 must lie in [0, 1]"
                )
            }
            Smoother::Cool { lam0 } => {
                ensure!((0.0..=1.0).contains(&lam0), "cool lam0 must lie in [0, 1]")
            }
            Smoother::Geocool { ratio, stages } => {
                ensure!(
                    ratio.is_finite() && ratio >= 1.0,
                    "geocool ratio must be finite and at least 1"
                );
                ensure!(stages >= 2, "geocool stages must be at least 2")
            }
            Smoother::Tcycle { len, .. } => ensure!(len > 0, "tcycle len must be positive"),
        }
        Ok(())
    }

    /// Kind and parameter bits, as they enter the job key.
    fn key_part(&self) -> String {
        match *self {
            Smoother::None => "none".into(),
            Smoother::Softmin { beta } => format!("softmin:beta={:016x}", beta.0.to_bits()),
            Smoother::Twohop { lam } => format!("twohop:lam={:016x}", lam.to_bits()),
            Smoother::Refpull { gamma } => format!("refpull:gamma={:016x}", gamma.to_bits()),
            Smoother::Stun { g } => format!("stun:g={:016x}", g.to_bits()),
            Smoother::Uniform { lam0 } => format!("uniform:lam0={:016x}", lam0.to_bits()),
            Smoother::Cool { lam0 } => format!("cool:lam0={:016x}", lam0.to_bits()),
            Smoother::Geocool { ratio, stages } => {
                format!("geocool:ratio={:016x}:stages={stages}", ratio.to_bits())
            }
            Smoother::Tcycle { len, decay } => format!("tcycle:len={len}:decay={decay}"),
        }
    }

    /// `-0.0` parameters as `0.0`, so equal values have one key.
    fn normalized(self) -> Self {
        match self {
            Smoother::Twohop { lam } => Smoother::Twohop { lam: lam + 0.0 },
            Smoother::Refpull { gamma } => Smoother::Refpull { gamma: gamma + 0.0 },
            Smoother::Uniform { lam0 } => Smoother::Uniform { lam0: lam0 + 0.0 },
            Smoother::Cool { lam0 } => Smoother::Cool { lam0: lam0 + 0.0 },
            Smoother::Geocool { ratio, stages } => Smoother::Geocool {
                ratio: ratio + 0.0,
                stages,
            },
            other => other,
        }
    }
}

/// The solver of a job and its parameters. Serialized flat into the result
/// record, where the tag is the `solver` field.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "solver", rename_all = "snake_case")]
pub enum SolverJob {
    Sa {
        /// The rounded `theta` the temperature was derived from; `None`
        /// (`null`) when the specification gives `temperatures`.
        theta: Option<f64>,
        temperature: f64,
        smoother: Smoother,
    },
}

impl SolverJob {
    /// Solver tag, parameter bits and smoother, as they enter the job key.
    pub fn key_part(&self) -> String {
        match self {
            SolverJob::Sa {
                temperature,
                smoother,
                ..
            } => format!(
                "sa|T={:016x}|{}",
                temperature.to_bits(),
                smoother.key_part()
            ),
        }
    }
}

/// One job of the direct product.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    /// Index into [`PilotSpec::graphs`].
    pub graph: usize,
    pub neighborhood: Neighborhood,
    pub solver: SolverJob,
    pub seed: u64,
}

/// `round(theta, 2)` of Python: the double nearest to the decimal value of
/// `theta` correctly rounded to two places (ties of the exact binary value to
/// even). Rust formats with a precision by the same rule.
pub fn round2(theta: f64) -> f64 {
    format!("{theta:.2}")
        .parse()
        .expect("a formatted finite float parses")
}

/// `(round(theta, 2), 10.0 ** round(theta, 2))`: the temperature expression
/// of `experiments_sa_eo/make_baseline_v1.py`, so the same theta gives the
/// temperature bits of the baseline (both call the platform `pow`).
pub fn temperature_from_theta(theta: f64) -> (f64, f64) {
    let rounded = round2(theta);
    (rounded, 10f64.powf(rounded))
}

impl PilotSpec {
    /// Read and parse a TOML specification.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid pilot spec {}", path.display()))
    }

    /// Parse a TOML specification.
    pub fn parse(text: &str) -> Result<Self> {
        Ok(toml::from_str(text)?)
    }

    /// The `(theta, temperature)` axis of SA.
    fn temperatures(&self) -> Result<Vec<(Option<f64>, f64)>> {
        match (self.thetas.is_empty(), self.temperatures.is_empty()) {
            (false, false) => bail!("give either thetas or temperatures, not both"),
            (true, true) => bail!("thetas or temperatures must not be empty"),
            (false, true) => self
                .thetas
                .iter()
                .map(|&theta| {
                    ensure!(theta.is_finite(), "thetas must be finite");
                    let (rounded, temperature) = temperature_from_theta(theta);
                    ensure!(
                        temperature.is_finite(),
                        "theta {theta} gives a non-finite temperature"
                    );
                    Ok((Some(rounded), temperature))
                })
                .collect(),
            (true, false) => self
                .temperatures
                .iter()
                .map(|&temperature| {
                    ensure!(
                        temperature.is_finite() && temperature >= 0.0,
                        "temperatures must be finite and non-negative"
                    );
                    Ok((None, temperature + 0.0))
                })
                .collect(),
        }
    }

    /// Validate the specification and expand it into jobs, in the order
    /// `graphs × neighborhoods × temperatures × smoothers × run_seeds`.
    pub fn jobs(&self) -> Result<Vec<Job>> {
        ensure!(
            self.alpha.is_finite() && self.alpha >= 0.0,
            "alpha must be finite and non-negative"
        );
        ensure!(self.max_steps > 0, "max_steps must be positive");
        ensure!(!self.run_seeds.is_empty(), "run_seeds must not be empty");
        ensure!(
            !self.neighborhoods.is_empty(),
            "neighborhoods must not be empty"
        );
        ensure!(!self.graphs.is_empty(), "graphs must not be empty");
        ensure!(!self.smoothers.is_empty(), "smoothers must not be empty");
        for smoother in &self.smoothers {
            smoother.validate()?;
        }
        let temperatures = self.temperatures()?;
        let mut jobs = Vec::new();
        for (graph, graph_spec) in self.graphs.iter().enumerate() {
            let n = graph_spec.node_count as f64;
            ensure!(
                (n * (n - 1.0) / 2.0 + self.alpha * n * n).is_finite(),
                "maximum possible score is not finite"
            );
            for &neighborhood in &self.neighborhoods {
                ensure!(
                    neighborhood == Neighborhood::Flip || graph_spec.node_count.is_multiple_of(2),
                    "swap requires an even node count"
                );
                for &(theta, temperature) in &temperatures {
                    for &smoother in &self.smoothers {
                        for &seed in &self.run_seeds {
                            jobs.push(Job {
                                graph,
                                neighborhood,
                                solver: SolverJob::Sa {
                                    theta,
                                    temperature,
                                    smoother: smoother.normalized(),
                                },
                                seed,
                            });
                        }
                    }
                }
            }
        }
        Ok(jobs)
    }
}
