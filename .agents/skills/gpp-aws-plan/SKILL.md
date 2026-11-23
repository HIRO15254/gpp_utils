---
name: gpp-aws-plan
description: Plan a deadline-feasible, low-cost AWS fleet for gpp workloads using historical evidence, current quote snapshots, and representative benchmark validation. Planning only; never launch AWS resources.
---

# AWS deadline and cost planning

Use this skill when asked to compare AWS execution plans for gpp. It is an offline decision aid, not an AWS provisioner. Do not run AWS actions or experiments without explicit authorization. Distinguish measured data, quotes, estimates, and assumptions; never present old prices or hypothetical example numbers as current quotes.

## Evidence and preparation

1. Establish the exact remaining workload, deadline and timezone, and existing reusable results. Follow `AGENTS.md`: the canonical baseline is `experiments_sa_eo/make_baseline_v1.py` / `baseline_v1.toml`; preserve exact condition IDs and don't mix legacy runs. Group independent, non-preemptible jobs by comparable runtime and count only unfinished jobs. Account separately for local execution only if its assignment is actually known.
2. Use repository history as evidence, not a current performance guarantee: `experiments_sa_eo/aws_mulflip1e8_v1.py` lines 1–15 and 59–74 describe the 2026-11 run, its measured/estimated CPU-speed assumptions, regions and quotas; `experiments_sa_eo/aws_mulflip1e8_v1/ledger.json` and `watch.log` contain historical observations. Historical costs and quotas are not current quotes. `docs/performance.md` explains benchmark and output-equivalence contracts. Match graph size, algorithm, move type, steps, measurement/basin settings, CPU architecture, build and parallelism before transferring a runtime; explain any mismatch.
3. Obtain user-supplied current price snapshots or, only if authorized, read-only AWS quotes. Record source, timestamp, region, AZ, OS, tenancy, instance type, Spot/on-demand and currency for each candidate. Verify current quota and capacity separately; price is not capacity. Set `max_instances` to the practical cap including vCPU quota and memory, and `slots_per_instance` to measured sustainable concurrency, not blindly vCPU count. An unquoted or unvalidated candidate is not a supported recommendation.
4. Validate each candidate architecture/build using representative short runs across job classes and concurrency levels; record raw durations, sample counts, spread, source and environment. Include startup, build, data transfer, output saving and teardown in elapsed-time assumptions, and use conservative duration estimates or an explicit `runtime_multiplier >= 1`. Compare outputs to the required reference, including condition IDs and logical results; `docs/performance.md` does not guarantee bit-identical outputs across architectures. Reject candidates that fail equivalence. Do not claim benchmark validation happened if it did not. If measurements or quotes are missing, provide an explicitly provisional sensitivity analysis and identify what is missing.
Hard deadline means Spot is not an eligible candidate: interruptions and loss of capacity cannot be bounded by a price or runtime multiplier. The exact planner excludes Spot and reports it; the heuristic rejects non-on-demand input. On-demand capacity is also not guaranteed: state the capacity assumption and obtain an appropriate reservation or other capacity assurance separately before claiming a hard deadline can actually be met. The tools establish only model feasibility.

## Exact mixed-fleet path

For small workloads use the standard-library exhaustive optimizer:

```sh
python -B .agents/skills/gpp-aws-plan/exact.py .agents/skills/gpp-aws-plan/mixed-example.json
```

The synthetic example has two one-hour jobs and two one-slot types, each fast at only one class. A homogeneous fleet cannot meet the deadline; one of each type meets it at $2. The shared quota permits two vCPUs. These numbers are illustrative, not quotes or measured benchmarks.

The input has the same `jobs`, `deadline_hours`, `runtime_multiplier`, per-candidate durations, slot count, price, cap, startup, teardown and billing fields described below. Every candidate must specify `market` as `on_demand` or `spot`. Top-level `quotas` maps shared quota names to nonnegative integer limits; every candidate's `quota_usage` maps those names to its per-instance usage, with omitted entries treated as zero. Supply every relevant regional, account, type and other quota, and correctly associate each candidate with each quota. Quotas conservatively constrain all selected instances simultaneously even when some finish early. `fixed_cost` is a single top-level fleet cost; candidate-level nonzero fixed costs are rejected.

The solver enumerates every nonempty class-count pattern per candidate, finds its exact minimum makespan by exhaustive identical-slot assignment, discards patterns past the deadline, and uses exhaustive dynamic programming to select patterns subject to class counts, candidate instance caps and shared quotas. Each instance is billed only through its own startup, makespan and teardown, rounded by its own minimum and billing quantum. Each instance's `slots` lists job-class names in execution order per concurrent slot. Map each occurrence to a distinct disjoint shard from the workload manifest. Classes must be internally identical; independent jobs are indivisible, all VMs start at time zero, and no retries, interference, time-varying prices or capacity failure are modeled.

`optimal` means exhaustive optimality within this finite deterministic input model, not a guarantee about real AWS execution or a global optimum outside the supplied candidate set. Both tools parse decimal JSON numbers as exact rationals; output rational values are strings such as `"3/2"`, so boundary comparisons and billing rounding do not use binary floats. `infeasible` proves only that this same model has no solution. Exit 0 means optimal, 1 infeasible, and 2 invalid input or unknown/incomplete search; a killed or unfinished process provides neither proof nor incumbent. The exact solver limits input to 200 jobs, 100 candidates, 10,000 candidate-pattern combinations and 200,000 search steps; exceeding a limit or exhausting memory or recursion returns exit 2 with an unknown result, never infeasible. Runtime and memory can grow exponentially; use small bounded cases. Do not interpret the homogeneous heuristic's answer as an optimality or infeasibility proof for mixed fleets.

For millions of runs, first use the existing results manifest to remove completed condition-ID/seed pairs, then partition the remainder into a manageable number of **disjoint, exhaustive, indivisible shards**. Save a manifest mapping each shard ID to exact condition IDs and seeds, with a deterministic order and no duplicates. Group only shards with interchangeable conservative measured timings into a job class; each class `count` is the number of shards, not the number of individual runs. Benchmark actual shards at the intended concurrency and include per-shard overhead. The returned per-slot class occurrences must each be resolved to one unique manifest shard, preserving their order. Verify coverage, no overlap and reusable-output identity before execution. This produces a shard-granularity optimum, not an optimum over all individual-run partitions; grouping, load variation, and shard size affect feasibility and cost. If all work is already complete, pass `\"jobs\": []` and `\"candidates\": []` to obtain a zero-EC2, zero-cost plan (other sunk or external costs are outside that plan).

The exact result includes `lower_bound_cost`: fixed cost plus the sum over each job of the cheapest candidate's (duration × hourly price / slots / 3600), ignoring startup, rounding, quota and capacity restrictions. It is a model-only compute lower bound, not necessarily attainable; compare it with the selected plan's cost to quantify the modeled optimality gap to this relaxation. A null bound means there were no eligible candidates. For shard inputs the bound is also shard-model-only, not a run-level lower bound.

### Optional two-phase Spot scenario (manual analysis only)

The tools do not optimize two-phase plans. To compare one, independently derive an on-demand fallback schedule for **all unfinished work**, not expected progress, using `exact.py` and a capacity reservation or otherwise assured on-demand capacity. Reserve quota for fallback while Spot is running, account for any reservation charges and simultaneous overlap, and choose a latest switch time no later than deadline minus fallback startup, full worst-case fallback makespan, teardown and a measured checkpoint/transfer/decision margin. Confirm the fallback plan is feasible at that remaining time even if Spot completes nothing, checkpoints fail, or all Spot instances interrupt. Start fallback earlier if progress or capacity assumptions degrade; never count uncommitted Spot results. Compare an all-on-demand plan against this explicit scenario: bounded cost = capped worst-case Spot spend through switch + full fallback cost + reservation, storage, transfer and overlap charges; expected cost requires a stated price/progress/interruption distribution, checkpoint policy and calculation and is not a hard upper bound. If capacity, maximum Spot spend, checkpoint behavior or timing cannot be assured, mark the scenario unbounded/not deadline-guaranteed; never present pure Spot as hard-deadline safe. A manual scenario is not an optimizer-produced or executed plan.

### Benchmark and output validation

Before using estimates as a recommendation, gather repeat timings for each representative job class on every candidate at the specified simultaneous slot count, including initialization, validation and output persistence, and measure startup/teardown separately. Use conservative observed timings, record environment, raw samples and benchmark source, and repeat at the workload's graph sizes and solver settings. Compare condition IDs and all required logical output to a trusted reference under `docs/performance.md`; reject any mismatched candidate, especially across architectures. Keep benchmark evidence and source URLs/timestamps for quotes with the plan. Without this evidence mark the result provisional; never substitute the synthetic example for validation.

## Scalable homogeneous heuristic

From repository root, with Python 3:

```sh
python -B .agents/skills/gpp-aws-plan/plan.py .agents/skills/gpp-aws-plan/example.json
```

The synthetic example is not an AWS quote. One cheap VM finishes at the inclusive 7200-second deadline for $2. Two cheap VMs finish in 3600 seconds for the same $2, so the shorter elapsed time breaks the tie in their favor. The output lists all modeled fleet sizes and the recommended row. Exit 0 means a feasible schedule was found, 1 means no tested schedule was feasible, and 2 means invalid input or a search limit.

Copy the JSON to an external working file and replace the example data. `jobs` contains unique class names and positive integer counts. Each candidate has a unique `id`, `market: "on_demand"`, positive integer `slots_per_instance` and `max_instances`, nonnegative `price_per_hour`, and a positive `seconds_per_job` entry for every job class. `deadline_hours` is the available wall time from fleet start, and `runtime_multiplier` multiplies job times only. Optional per-candidate `startup_seconds`, `teardown_seconds`, `minimum_billable_seconds`, `billing_quantum_seconds` (default 1), and `fixed_cost` default to zero except the quantum. Use a consistent currency; add all estimated non-compute cost to `fixed_cost`, or separately report costs not included. The heuristic rejects shared quota fields; set each homogeneous candidate cap to a safe value or use the exact solver.

The heuristic expands at most 100,000 jobs and caps its estimated scheduling work at 2,000,000 units across candidates; exceeding either limit returns exit 2 rather than a feasibility conclusion.

For each homogeneous candidate and each size 1 through its cap, the script schedules longest jobs first onto the earliest-available identical slot, then charges **all instances** for the common startup + makespan + teardown, rounded up to the specified billing quantum and minimum. All instances start together and stop together. `fixed_cost` is charged once per fleet. The cheapest feasible row is optimal only among these enumerated candidate/size/LPT schedules, not across all possible job assignments or mixed fleets; LPT can miss a feasible schedule. No dependencies, retries, queueing, interruption risk, changing prices, heterogeneous workers, early VM shutdown, taxes, credits, or transfer/storage charges are automatically modeled. Include them conservatively in supplied inputs or explicitly exclude them from the cost claim. Consult current AWS billing rules for each quote rather than assuming the default quantum/minimum represents them.

## Report and check cases

Report the selected row, alternatives and infeasible rows, input provenance and timestamp, deadline margin, cost components, benchmark/equivalence status, quota/capacity assumptions, and all exclusions. If none is feasible, report that result rather than inventing a fleet; consider more candidates or a different deadline only as explicitly labeled scenarios.

Manual heuristic checks: the supplied example recommends two cheap VMs at $2; a deadline below half an hour rules out every example schedule (exit 1); zero slots or missing class timing is invalid (exit 2). A larger runtime multiplier or startup time can move a fleet past the inclusive deadline.

Run deterministic exact-planner unit tests from the repository root:

```sh
python -B .agents/skills/gpp-aws-plan/test_exact.py
```

These cover the non-LPT slot witness, early release, exact decimal deadline and billing boundaries in both tools, a quota-limited mixed-only fleet, zero work, missing required fields, search limits, and malformed top-level input. Additional manual checks: adding a cheaper Spot candidate must not change the recommendation and must appear in `rejected_candidates`; invalid quotas and missing durations return exit 2.
