#!/usr/bin/env python3
"""Compare homogeneous AWS fleets using supplied measurements and quotes; offline only."""
import argparse
from fractions import Fraction
import heapq
import json
import math
from pathlib import Path

from scaling import estimate

class SearchLimitError(Exception):
    """Planning stopped without a feasibility conclusion."""




def number(value, name, minimum=0, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError(f"{name} must be a finite number")
    value = Fraction(value)
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be {'greater than' if strict else 'at least'} {minimum}")
    return value


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def json_fraction(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')

def mode_count(candidate):
    scaling = candidate.get('worker_scaling')
    if scaling is None:
        if 'worker_scaling' in candidate:
            raise ValueError('worker_scaling must be an object')
        return 1
    if not isinstance(scaling, dict) or not isinstance(scaling.get('workers'), list) or not scaling['workers']:
        raise ValueError('worker_scaling.workers must be a nonempty array')
    policy = scaling.get('policy', 'fixed')
    if policy not in ('fixed', 'per_shard'):
        raise ValueError('worker_scaling.policy must be fixed or per_shard')
    if policy == 'per_shard' and len(scaling['workers']) > 128:
        raise ValueError('worker_scaling has too many requested counts for per_shard (limit 128)')
    return 1 if policy == 'per_shard' else len(scaling['workers'])


def expand_candidates(candidates, names):
    """Expand worker modes without changing physical IDs or their instance caps."""

    expanded = []
    ids = set()
    for candidate in candidates:
        cid = candidate['id']
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ValueError('candidate IDs must be nonempty and unique')
        ids.add(cid)
        scaling = candidate.get('worker_scaling')
        if scaling is None:
            if 'worker_scaling' in candidate:
                raise ValueError(f'{cid}.worker_scaling must be an object')
            expanded.append((candidate, None, None))
            continue
        if not isinstance(scaling, dict) or not {'workers', 'samples'} <= set(scaling) or set(scaling) - {'workers', 'samples', 'policy'}:
            raise ValueError(f'{cid}.worker_scaling must contain workers and samples, with optional policy')
        if 'seconds_per_job' in candidate or 'slots_per_instance' in candidate:
            raise ValueError(f'{cid}: worker_scaling cannot be combined with slots or durations')
        workers, samples = scaling['workers'], scaling['samples']
        if not isinstance(workers, list) or not workers:
            raise ValueError(f'{cid}.worker_scaling.workers must be a nonempty array')
        for worker in workers:
            positive_int(worker, f'{cid}.worker_scaling.workers')
        if len(set(workers)) != len(workers):
            raise ValueError(f'{cid}.worker_scaling.workers must be unique')
        if not isinstance(samples, dict) or set(samples) != set(names):
            raise ValueError(f'{cid}.worker_scaling.samples must match job names exactly')
        estimates, diagnostics = {}, {}
        for name in names:
            estimates[name], diagnostics[name] = estimate(samples[name], workers)
        if scaling.get('policy', 'fixed') == 'per_shard':
            selected = {name: min(workers, key=lambda worker: (estimates[name][worker], worker))
                        for name in names}
            mode = dict(candidate)
            mode['slots_per_instance'] = 1
            mode['seconds_per_job'] = {name: estimates[name][selected[name]] for name in names}
            expanded.append((mode, selected, diagnostics))
        else:
            for worker in workers:
                mode = dict(candidate)
                mode['slots_per_instance'] = 1
                mode['seconds_per_job'] = {name: estimates[name][worker] for name in names}
                expanded.append((mode, worker, diagnostics))
    return expanded



def plan(data):
    deadline = number(data['deadline_hours'], 'deadline_hours', strict=True) * 3600
    if 'quotas' in data or any('quota_usage' in candidate for candidate in data.get('candidates', [])):
        raise ValueError('shared quota fields are unsupported by the homogeneous heuristic; use exact.py')
    safety = number(data.get('runtime_multiplier', 1), 'runtime_multiplier', minimum=1)
    jobs = data['jobs']
    candidates = data['candidates']
    if not jobs or not candidates:
        raise ValueError('jobs and candidates must be nonempty')
    names = set()
    for job in jobs:
        name = job['name']
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('job names must be nonempty and unique')
        names.add(name)
        positive_int(job['count'], f'{name}.count')
    task_count = sum(job['count'] for job in jobs)
    if task_count > 100000:
        raise SearchLimitError('heuristic task limit exceeded (100000); use smaller measured shards')
    # Reject oversized searches before fitting any worker-scaling models.
    projected_work = 0
    for candidate in candidates:
        maximum = positive_int(candidate['max_instances'], 'max_instances')
        count = mode_count(candidate)
        slots = 1 if 'worker_scaling' in candidate else positive_int(candidate['slots_per_instance'], 'slots_per_instance')
        projected_work += count * (maximum * task_count + slots * maximum * (maximum + 1) // 2)
        if projected_work > 2000000:
            raise SearchLimitError('heuristic work limit exceeded (2000000); reduce candidate sizes or shards')
    work_budget = 0
    results = []
    modes = expand_candidates(candidates, names)
    for candidate, workers, diagnostics in modes:
        cid = candidate['id']
        if candidate.get('market') != 'on_demand':
            raise ValueError(f'{cid}.market must be on_demand for a hard-deadline plan')
        slots = positive_int(candidate['slots_per_instance'], f'{cid}.slots_per_instance')
        maximum = positive_int(candidate['max_instances'], f'{cid}.max_instances')
        work_budget += maximum * task_count + slots * maximum * (maximum + 1) // 2
        if work_budget > 2000000:
            raise SearchLimitError('heuristic work limit exceeded (2000000); reduce candidate sizes or shards')
        price = number(candidate['price_per_hour'], f'{cid}.price_per_hour')
        startup = number(candidate.get('startup_seconds', 0), f'{cid}.startup_seconds')
        teardown = number(candidate.get('teardown_seconds', 0), f'{cid}.teardown_seconds')
        fixed = number(candidate.get('fixed_cost', 0), f'{cid}.fixed_cost')
        quantum = number(candidate.get('billing_quantum_seconds', 1), f'{cid}.billing_quantum_seconds', strict=True)
        minimum = number(candidate.get('minimum_billable_seconds', 0), f'{cid}.minimum_billable_seconds')
        durations = candidate['seconds_per_job']
        if set(durations) != names:
            raise ValueError(f'{cid}.seconds_per_job must match the job names exactly')
        tasks = []
        for job in jobs:
            duration = number(durations[job['name']], f"{cid}.{job['name']}", strict=True) * safety
            tasks.extend([(duration, job['name'])] * job['count'])
        # LPT is deterministic, but is not an exact optimal multiprocessor schedule.
        tasks.sort(key=lambda task: (-task[0], task[1]))
        for count in range(1, maximum + 1):
            lanes = [(Fraction(0), i) for i in range(count * slots)]
            heapq.heapify(lanes)
            for duration, _ in tasks:
                available, lane = heapq.heappop(lanes)
                heapq.heappush(lanes, (available + duration, lane))
            work_seconds = max(t for t, _ in lanes)
            elapsed = startup + work_seconds + teardown
            billed = math.ceil(max(elapsed, minimum) / quantum) * quantum
            cost = count * billed / 3600 * price + fixed
            row = {'candidate': cid, 'instances': count, 'slots_per_instance': slots,
                   'elapsed_seconds': elapsed, 'billable_seconds_per_instance': billed,
                   'estimated_cost': cost, 'feasible': elapsed <= deadline}
            if workers is not None:
                row['workers_by_class' if isinstance(workers, dict) else 'workers'] = workers
            results.append(row)
    results.sort(key=lambda row: (row['estimated_cost'], row['elapsed_seconds'], row['candidate'], row['instances']))
    feasible = [row for row in results if row['feasible']]
    return {'currency': data.get('currency', 'USD'), 'deadline_seconds': deadline,
            'scope': 'homogeneous LPT schedules; deterministic supplied or modeled durations and prices',
            'worker_scaling_diagnostics': {c['id']: d for c, w, d in modes if w is not None},
            'runtime_multiplier': safety, 'recommendation': feasible[0] if feasible else None,
            'comparisons': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON workload and quote snapshot')
    args = parser.parse_args()
    try:
        with args.input.open(encoding='utf-8') as file:
            result = plan(json.load(file, parse_float=Fraction))
        print(json.dumps(result, indent=2, allow_nan=False, default=json_fraction))
    except (SearchLimitError, MemoryError) as exc:
        parser.exit(2, f'Unknown: heuristic incomplete: {exc}\n')
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.exit(2, f'Invalid planning input: {exc}\n')
    return 0 if result['recommendation'] is not None else 1


if __name__ == '__main__':
    raise SystemExit(main())
