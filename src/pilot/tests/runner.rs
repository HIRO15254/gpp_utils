//! The specification, job keys, records, parallel execution and resume
//! (SPEC section 6).

use super::super::runner::{RESULTS_FILE, RunOptions, RunSummary, job_key, run_job, run_spec};
use super::super::spec::{Beta, PilotSpec, Smoother, SolverJob, round2, temperature_from_theta};
use crate::experiment::config::{GraphKind, Neighborhood};
use crate::graph_partition::Graph;
use crate::optimization::CancellationToken;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// The example of SPEC section 6.
const SPEC_EXAMPLE: &str = r#"
alpha = 0.05
max_steps = 1000000
run_seeds = [0, 1, 2, 3]
neighborhoods = ["flip"]
thetas = [-1.0, -0.9, -0.8]

[[graphs]]
kind = "geometric"
node_count = 500
expected_degree = 5.0
seed = 0

[[smoothers]]
kind = "none"
[[smoothers]]
kind = "softmin"
beta = 1.0
[[smoothers]]
kind = "twohop"
lam = 0.5
[[smoothers]]
kind = "refpull"
gamma = 0.02
[[smoothers]]
kind = "stun"
g = 0.05
"#;

/// A small specification covering both neighborhoods, both graph kinds and
/// every smoother: 2 graphs × 2 neighborhoods × 2 thetas × 6 smoothers ×
/// `seeds` seeds.
fn small_spec(seeds: &str) -> PilotSpec {
    PilotSpec::parse(&format!(
        r#"
max_steps = 1500
run_seeds = {seeds}
neighborhoods = ["flip", "swap"]
thetas = [-0.5, 0.0]

[[graphs]]
kind = "geometric"
node_count = 40
expected_degree = 5.0
seed = 4
[[graphs]]
kind = "random"
node_count = 36
expected_degree = 4.0
seed = 1

[[smoothers]]
kind = "none"
[[smoothers]]
kind = "softmin"
beta = 1.0
[[smoothers]]
kind = "softmin"
beta = "inf"
[[smoothers]]
kind = "twohop"
lam = 0.5
[[smoothers]]
kind = "refpull"
gamma = 0.02
[[smoothers]]
kind = "stun"
g = 0.05
"#
    ))
    .unwrap()
}

fn quiet(threads: usize) -> RunOptions {
    RunOptions {
        threads: Some(threads),
        max_seconds: None,
        quiet: true,
    }
}

/// The lines of the result file as JSON values.
fn read_lines(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join(RESULTS_FILE))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Records by key, without the wall-clock field.
fn by_key(lines: Vec<Value>) -> BTreeMap<String, Value> {
    let count = lines.len();
    let map: BTreeMap<String, Value> = lines
        .into_iter()
        .map(|mut line| {
            line.as_object_mut().unwrap().remove("elapsed_ms").unwrap();
            (line["key"].as_str().unwrap().to_owned(), line)
        })
        .collect();
    assert_eq!(map.len(), count, "a key appears twice");
    map
}

#[test]
fn spec_example_parses_and_expands() {
    let spec = PilotSpec::parse(SPEC_EXAMPLE).unwrap();
    assert_eq!(spec.alpha, 0.05);
    assert_eq!(spec.graphs[0].kind, GraphKind::Geometric);
    let jobs = spec.jobs().unwrap();
    // 1 graph × 1 neighborhood × 3 thetas × 5 smoothers × 4 seeds.
    assert_eq!(jobs.len(), 60);
    assert_eq!(jobs[0].seed, 0);
    assert_eq!(jobs[3].seed, 3);
    assert_eq!(
        jobs[4].solver,
        SolverJob::Sa {
            theta: Some(-1.0),
            temperature: 0.1,
            smoother: Smoother::Softmin { beta: Beta(1.0) },
        }
    );
    assert_eq!(jobs[59].neighborhood, Neighborhood::Flip);

    // alpha defaults to 0.05; beta accepts "inf" and the bare TOML float.
    for beta in ["\"inf\"", "inf"] {
        let text = SPEC_EXAMPLE
            .replace("alpha = 0.05\n", "")
            .replace("beta = 1.0", &format!("beta = {beta}"));
        let spec = PilotSpec::parse(&text).unwrap();
        assert_eq!(spec.alpha, 0.05);
        assert_eq!(
            spec.smoothers[1],
            Smoother::Softmin {
                beta: Beta(f64::INFINITY)
            }
        );
    }
    // Temperatures instead of thetas.
    let direct = SPEC_EXAMPLE.replace("thetas = [-1.0, -0.9, -0.8]", "temperatures = [0.1, 1]");
    let jobs = PilotSpec::parse(&direct).unwrap().jobs().unwrap();
    assert_eq!(jobs.len(), 40);
    assert!(matches!(
        jobs[0].solver,
        SolverJob::Sa {
            theta: None,
            temperature,
            ..
        } if temperature == 0.1
    ));
}

/// The sample next to the SPEC stays a valid specification.
#[test]
fn sample_specification_is_valid() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("experiments_sa_eo/smoothing_pilot_v1/sample.toml");
    let spec = PilotSpec::load(&path).unwrap();
    // 2 graphs × 2 neighborhoods × 1 theta × 6 smoothers × 4 seeds.
    assert_eq!(spec.jobs().unwrap().len(), 96);
    assert_eq!(spec.max_steps, 1_000_000);
}

#[test]
fn invalid_specifications_are_rejected() {
    let jobs = |text: &str| PilotSpec::parse(text).and_then(|spec| spec.jobs());
    assert!(jobs(SPEC_EXAMPLE).is_ok());
    for (from, to) in [
        ("max_steps = 1000000", "max_steps = 0"),
        ("run_seeds = [0, 1, 2, 3]", "run_seeds = []"),
        ("neighborhoods = [\"flip\"]", "neighborhoods = []"),
        ("neighborhoods = [\"flip\"]", "neighborhoods = [\"flap\"]"),
        ("thetas = [-1.0, -0.9, -0.8]", "thetas = []"),
        (
            "thetas = [-1.0, -0.9, -0.8]",
            "thetas = [0.0]\ntemperatures = [1.0]",
        ),
        ("thetas = [-1.0, -0.9, -0.8]", "temperatures = [-1.0]"),
        ("thetas = [-1.0, -0.9, -0.8]", "thetas = [400.0]"),
        ("alpha = 0.05", "alpha = -1.0"),
        ("alpha = 0.05", "alpha = 0.05\nunknown = 1"),
        ("beta = 1.0", "beta = 0.0"),
        ("beta = 1.0", "beta = \"big\""),
        ("beta = 1.0", "beta = 1.0\nextra = 2"),
        ("lam = 0.5", "lam = 1.5"),
        ("gamma = 0.02", "gamma = -0.02"),
        ("g = 0.05", "g = 0.0"),
        ("kind = \"stun\"", "kind = \"tunnel\""),
    ] {
        assert!(SPEC_EXAMPLE.contains(from), "{from}");
        assert!(
            jobs(&SPEC_EXAMPLE.replace(from, to)).is_err(),
            "{from} -> {to}"
        );
    }
    // Swap needs an even vertex count.
    let swap = SPEC_EXAMPLE.replace("[\"flip\"]", "[\"swap\"]");
    assert!(jobs(&swap).is_ok());
    assert!(jobs(&swap.replace("node_count = 500", "node_count = 501")).is_err());
    // No smoothers at all.
    let cut = SPEC_EXAMPLE.find("[[smoothers]]").unwrap();
    assert!(jobs(&SPEC_EXAMPLE[..cut]).is_err());
}

/// `round(theta, 2)` of Python and `T = 10^theta` with the bits of the
/// baseline: all 81 temperatures of `baseline_v1.toml`.
#[test]
fn thetas_give_the_baseline_temperatures() {
    for (theta, expected) in [
        (-0.5, -0.5),
        (0.125, 0.12),
        (0.375, 0.38),
        (2.675, 2.67),
        (0.045, 0.04),
        (-1.4999999, -1.5),
        (1.0, 1.0),
    ] {
        assert_eq!(round2(theta).to_bits(), f64::to_bits(expected), "{theta}");
    }
    assert_eq!(temperature_from_theta(0.0), (0.0, 1.0));
    assert_eq!(temperature_from_theta(-1.0), (-1.0, 0.1));

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("experiments_sa_eo/baseline_v1.toml");
    let baseline: toml::Value = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let temperatures: Vec<f64> = baseline["solvers"][0]["temperatures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_float().unwrap())
        .collect();
    assert_eq!(temperatures.len(), 81);
    for (i, hundredths) in (-150..=250).step_by(5).enumerate() {
        // `thetas()` and `temperature()` of make_baseline_v1.py.
        let theta = round2(f64::from(hundredths) / 100.0);
        let (rounded, temperature) = temperature_from_theta(theta);
        assert_eq!(rounded.to_bits(), theta.to_bits());
        assert_eq!(
            temperature.to_bits(),
            temperatures[i].to_bits(),
            "theta {theta}: {temperature:e} is not the baseline's {:e}",
            temperatures[i]
        );
    }
}

/// Keys are unique, hold every identifying quantity bit for bit, and do not
/// depend on the order of the specification.
#[test]
fn job_keys_identify_jobs() {
    let spec = small_spec("[0, 1]");
    let jobs = spec.jobs().unwrap();
    assert_eq!(jobs.len(), 2 * 2 * 2 * 6 * 2);
    let hashes = ["aa", "bb"];
    let keys: Vec<String> = jobs
        .iter()
        .map(|job| job_key(job, hashes[job.graph], spec.alpha, spec.max_steps))
        .collect();
    assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    let (_, warm) = temperature_from_theta(-0.5);
    assert_eq!(
        keys[0],
        format!(
            "pilot-v1|g=aa|flip|alpha={:016x}|steps=1500|sa|T={:016x}|none|seed=0",
            0.05f64.to_bits(),
            warm.to_bits()
        )
    );
    assert!(
        keys.iter()
            .any(|key| key.contains(&format!("|softmin:beta={:016x}|", f64::INFINITY.to_bits())))
    );
    // Every component changes the key.
    let job = &jobs[0];
    let base = job_key(job, "aa", 0.05, 1500);
    assert_ne!(base, job_key(job, "ab", 0.05, 1500));
    assert_ne!(base, job_key(job, "aa", 0.05000000000000001, 1500));
    assert_ne!(base, job_key(job, "aa", 0.05, 1501));
    let mut other = job.clone();
    other.seed = 9;
    assert_ne!(base, job_key(&other, "aa", 0.05, 1500));
    other = job.clone();
    other.neighborhood = Neighborhood::Swap;
    assert_ne!(base, job_key(&other, "aa", 0.05, 1500));
    let with = |temperature: f64, smoother: Smoother| {
        let mut other = job.clone();
        other.solver = SolverJob::Sa {
            theta: None,
            temperature,
            smoother,
        };
        job_key(&other, "aa", 0.05, 1500)
    };
    // `theta` is a label of the temperature and not part of the key.
    assert_eq!(base, with(warm, Smoother::None));
    assert_ne!(
        base,
        with(f64::from_bits(warm.to_bits() + 1), Smoother::None)
    );
    for smoother in [
        Smoother::Softmin { beta: Beta(1.0) },
        Smoother::Softmin {
            beta: Beta(1.0000000000000002),
        },
        Smoother::Twohop { lam: 1.0 },
        Smoother::Refpull { gamma: 1.0 },
        Smoother::Stun { g: 1.0 },
    ] {
        assert_ne!(base, with(warm, smoother), "{smoother:?}");
    }
    assert_ne!(
        with(warm, Smoother::Softmin { beta: Beta(1.0) }),
        with(
            warm,
            Smoother::Softmin {
                beta: Beta(1.0000000000000002)
            }
        )
    );
    // A repeated axis value is a duplicate job.
    let mut doubled = spec.clone();
    doubled.thetas.push(-0.5);
    let dir = tempfile::tempdir().unwrap();
    let error = run_spec(&doubled, dir.path(), &quiet(1)).unwrap_err();
    assert!(format!("{error:#}").contains("twice"), "{error:#}");
}

/// The record of a job has the fields of the SPEC, one entry per checkpoint
/// in every series.
#[test]
fn records_have_the_documented_shape() {
    let spec = small_spec("[3]");
    let dir = tempfile::tempdir().unwrap();
    let summary = run_spec(&spec, dir.path(), &quiet(2)).unwrap();
    assert_eq!(
        summary,
        RunSummary {
            total: 48,
            already_done: 0,
            completed: 48,
            not_started: 0
        }
    );
    let lines = read_lines(dir.path());
    assert_eq!(lines.len(), 48);
    let checkpoints: Vec<u64> = (0..=9)
        .chain((1..=9).map(|digit| digit * 10))
        .chain((1..=9).map(|digit| digit * 100))
        .chain([1000, 1500])
        .collect();
    let mut kinds = HashSet::new();
    for line in &lines {
        let object = line.as_object().unwrap();
        let mut fields: Vec<&str> = object.keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec![
            "alpha",
            "applied",
            "basin_best",
            "basin_cur",
            "elapsed_ms",
            "f_best",
            "f_cur",
            "graph",
            "key",
            "max_steps",
            "neighborhood",
            "phi_cur",
            "seed",
            "size_diff",
            "smoother",
            "solver",
            "steps",
            "temperature",
            "theta",
        ];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(line["solver"], "sa");
        assert_eq!(line["seed"], 3);
        assert_eq!(line["max_steps"], 1500);
        assert_eq!(line["alpha"], 0.05);
        assert!(line["elapsed_ms"].as_f64().unwrap() >= 0.0);
        let graph = line["graph"].as_object().unwrap();
        assert_eq!(graph.len(), 5);
        assert_eq!(graph["hash"].as_str().unwrap().len(), 64);
        assert!(
            (graph["kind"] == "geometric" && graph["n"] == 40 && graph["d"] == 5.0)
                || (graph["kind"] == "random" && graph["n"] == 36 && graph["d"] == 4.0)
        );
        let theta = line["theta"].as_f64().unwrap();
        assert_eq!(
            line["temperature"].as_f64().unwrap().to_bits(),
            temperature_from_theta(theta).1.to_bits()
        );
        let steps: Vec<u64> = line["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|step| step.as_u64().unwrap())
            .collect();
        assert_eq!(steps, checkpoints);
        for series in [
            "f_cur",
            "f_best",
            "phi_cur",
            "basin_cur",
            "basin_best",
            "size_diff",
            "applied",
        ] {
            let values = line[series].as_array().unwrap();
            assert_eq!(values.len(), checkpoints.len(), "{series}");
            assert!(values.iter().all(Value::is_number), "{series}");
        }
        let column = |name: &str| -> Vec<f64> {
            line[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect()
        };
        let (f_cur, f_best) = (column("f_cur"), column("f_best"));
        let (basin_cur, basin_best) = (column("basin_cur"), column("basin_best"));
        let (applied, size_diff) = (column("applied"), column("size_diff"));
        assert_eq!(applied[0], 0.0);
        assert_eq!(f_cur[0], f_best[0]);
        for i in 0..checkpoints.len() {
            assert!(f_best[i] <= f_cur[i]);
            assert!(basin_cur[i] <= f_cur[i] && basin_best[i] <= f_best[i]);
            if i > 0 {
                assert!(f_best[i] <= f_best[i - 1] && applied[i] >= applied[i - 1]);
                assert!(applied[i] <= checkpoints[i] as f64);
            }
            if line["neighborhood"] == "swap" {
                assert_eq!(size_diff[i], 0.0);
            }
        }
        let smoother = line["smoother"].as_object().unwrap();
        let kind = smoother["kind"].as_str().unwrap();
        match kind {
            "none" => {
                assert_eq!(smoother.len(), 1);
                assert_eq!(column("phi_cur"), f_cur);
            }
            "softmin" => assert!(smoother["beta"] == 1.0 || smoother["beta"] == "inf"),
            "twohop" => assert_eq!(smoother["lam"], 0.5),
            "refpull" => assert_eq!(smoother["gamma"], 0.02),
            "stun" => assert_eq!(smoother["g"], 0.05),
            other => panic!("unexpected smoother {other}"),
        }
        kinds.insert(format!(
            "{kind}{}",
            smoother.get("beta").map_or(String::new(), Value::to_string)
        ));
    }
    assert_eq!(kinds.len(), 6);
}

/// The result of a job does not depend on the thread count or on the order
/// of execution, and equals a direct call of `run_job`.
#[test]
fn results_do_not_depend_on_the_thread_count() {
    let spec = small_spec("[0, 1]");
    let single = tempfile::tempdir().unwrap();
    let parallel = tempfile::tempdir().unwrap();
    let first = run_spec(&spec, single.path(), &quiet(1)).unwrap();
    let second = run_spec(&spec, parallel.path(), &quiet(3)).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.completed, 96);
    let single = by_key(read_lines(single.path()));
    let parallel = by_key(read_lines(parallel.path()));
    assert_eq!(single.len(), 96);
    assert_eq!(single, parallel);

    // The same records from `run_job`, in the reverse order.
    let jobs = spec.jobs().unwrap();
    let graphs: Vec<Graph> = spec
        .graphs
        .iter()
        .map(|graph| Graph::generate(graph, &CancellationToken::new()).unwrap())
        .collect();
    for job in jobs.iter().rev().step_by(7) {
        let graph = &graphs[job.graph];
        let info = super::super::runner::GraphInfo {
            kind: spec.graphs[job.graph].kind,
            n: spec.graphs[job.graph].node_count,
            d: spec.graphs[job.graph].expected_degree,
            seed: spec.graphs[job.graph].seed,
            hash: graph.content_hash(),
        };
        let record = run_job(graph, &info, job, spec.alpha, spec.max_steps).unwrap();
        let mut value = serde_json::to_value(&record).unwrap();
        value.as_object_mut().unwrap().remove("elapsed_ms").unwrap();
        assert_eq!(single[&record.key], value);
        assert_eq!(
            record.key,
            job_key(job, &graph.content_hash(), spec.alpha, spec.max_steps)
        );
    }
}

/// A second start skips the jobs already in the file, keeps their lines
/// byte for byte, and ends with the records of an uninterrupted run. A
/// broken last line is ignored and its job runs again.
#[test]
fn resume_skips_finished_jobs_and_repairs_a_broken_tail() {
    let spec = small_spec("[0, 1]");
    let total = 96;
    let reference = tempfile::tempdir().unwrap();
    run_spec(&spec, reference.path(), &quiet(2)).unwrap();
    let reference = by_key(read_lines(reference.path()));

    // 1. A subset first (one seed), then the whole specification.
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join(RESULTS_FILE);
    let part = run_spec(&small_spec("[1]"), dir.path(), &quiet(2)).unwrap();
    assert_eq!((part.total, part.completed), (48, 48));
    let before = std::fs::read(&file).unwrap();
    let rest = run_spec(&spec, dir.path(), &quiet(2)).unwrap();
    assert_eq!(
        rest,
        RunSummary {
            total,
            already_done: 48,
            completed: 48,
            not_started: 0
        }
    );
    let after = std::fs::read(&file).unwrap();
    assert_eq!(&after[..before.len()], before.as_slice());
    assert_eq!(by_key(read_lines(dir.path())), reference);

    // 2. Nothing is left: the file is untouched.
    let again = run_spec(&spec, dir.path(), &quiet(2)).unwrap();
    assert_eq!((again.already_done, again.completed), (total, 0));
    assert_eq!(std::fs::read(&file).unwrap(), after);

    // 3. An interrupted write: the last line is cut in the middle.
    let last_line_start = after[..after.len() - 1]
        .iter()
        .rposition(|&byte| byte == b'\n')
        .unwrap()
        + 1;
    let cut = last_line_start + (after.len() - last_line_start) / 2;
    std::fs::write(&file, &after[..cut]).unwrap();
    let repaired = run_spec(&spec, dir.path(), &quiet(1)).unwrap();
    assert_eq!((repaired.already_done, repaired.completed), (total - 1, 1));
    let bytes = std::fs::read(&file).unwrap();
    assert_eq!(&bytes[..last_line_start], &after[..last_line_start]);
    assert_eq!(by_key(read_lines(dir.path())), reference);

    // 4. A complete last line without its newline is kept.
    std::fs::write(&file, &after[..after.len() - 1]).unwrap();
    let kept = run_spec(&spec, dir.path(), &quiet(1)).unwrap();
    assert_eq!((kept.already_done, kept.completed), (total, 0));
    assert_eq!(std::fs::read(&file).unwrap(), after);

    // 5. A line that is not a record is ignored; its neighbors count.
    let mut garbled = b"not json\n".to_vec();
    garbled.extend_from_slice(&after);
    std::fs::write(&file, &garbled).unwrap();
    let ignored = run_spec(&spec, dir.path(), &quiet(1)).unwrap();
    assert_eq!((ignored.already_done, ignored.completed), (total, 0));
}

/// `max_seconds`: past the limit no job starts and the call returns
/// normally; a later call finishes the rest.
#[test]
fn max_seconds_stops_starting_jobs() {
    let spec = small_spec("[0]");
    let dir = tempfile::tempdir().unwrap();
    let options = RunOptions {
        threads: Some(2),
        max_seconds: Some(0.0),
        quiet: true,
    };
    let stopped = run_spec(&spec, dir.path(), &options).unwrap();
    assert_eq!(
        stopped,
        RunSummary {
            total: 48,
            already_done: 0,
            completed: 0,
            not_started: 48
        }
    );
    assert!(read_lines(dir.path()).is_empty());
    let finished = run_spec(&spec, dir.path(), &quiet(2)).unwrap();
    assert_eq!((finished.completed, finished.not_started), (48, 0));
    for bad in [-1.0, f64::NAN] {
        let options = RunOptions {
            max_seconds: Some(bad),
            ..quiet(1)
        };
        assert!(run_spec(&spec, dir.path(), &options).is_err());
    }
    assert!(
        run_spec(
            &spec,
            dir.path(),
            &RunOptions {
                threads: Some(0),
                ..quiet(1)
            }
        )
        .is_err()
    );
}

/// A smoother that cannot run on a graph fails before any job starts.
#[test]
fn unusable_smoother_fails_before_running() {
    let mut spec = small_spec("[0]");
    // No edges: the 2-hop graph is empty.
    spec.graphs[1].expected_degree = 0.0;
    let dir = tempfile::tempdir().unwrap();
    let error = run_spec(&spec, dir.path(), &quiet(1)).unwrap_err();
    assert!(format!("{error:#}").contains("twohop"), "{error:#}");
    assert!(!dir.path().join(RESULTS_FILE).exists());
}
