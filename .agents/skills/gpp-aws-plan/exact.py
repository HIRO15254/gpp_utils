#!/usr/bin/env python3
"""Exhaustive offline mixed-fleet optimizer for small, bounded workloads."""
import argparse
from functools import lru_cache
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path

from plan import expand_candidates, json_fraction, mode_count, number, positive_int


class SearchLimitError(Exception):
    """The finite search was stopped without an optimality or infeasibility proof."""


class Budget:
    def __init__(self):
        self.remaining = 200000

    def step(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise SearchLimitError('search node limit exceeded (200000)')


def nonnegative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return value



def minimum_makespan(tasks, slots, budget):
    """Return an exact minimum and a corresponding per-lane class schedule."""
    tasks = tuple(sorted(tasks, key=lambda item: (-item[0], item[1])))
    best = sum(duration for duration, _ in tasks)
    loads = [Fraction(0)] * min(slots, len(tasks))
    lanes = [[] for _ in loads]
    best_lanes = [[name for _, name in tasks]] + [[] for _ in loads[1:]]

    def visit(index):
        nonlocal best, best_lanes
        budget.step()
        if index == len(tasks):
            best = max(loads)
            best_lanes = [lane.copy() for lane in lanes]
            return
        duration, name = tasks[index]
        seen = set()
        for lane, load in enumerate(loads):
            if load in seen or load + duration >= best:
                continue
            seen.add(load)
            loads[lane] += duration
            lanes[lane].append(name)
            visit(index + 1)
            lanes[lane].pop()
            loads[lane] = load
    visit(0)
    return best, best_lanes


def optimize(data):
    deadline = number(data['deadline_hours'], 'deadline_hours', strict=True) * 3600
    multiplier = number(data.get('runtime_multiplier', 1), 'runtime_multiplier', minimum=1)
    jobs = data['jobs']
    candidates = data['candidates']
    if not isinstance(jobs, list) or not isinstance(candidates, list):
        raise ValueError('jobs and candidates must be arrays')
    if not jobs:
        return {'status': 'optimal', 'scope': 'no remaining work', 'currency': data.get('currency', 'USD'),
                'deadline_seconds': deadline, 'lower_bound_cost': 0,
                'rejected_candidates': [], 'recommendation': {'estimated_cost': 0, 'fixed_cost': 0, 'instances': []}}
    if not candidates:
        raise ValueError('candidates must be nonempty when jobs remain')
    names = [job['name'] for job in jobs]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError('job names must be nonempty and unique')
    totals = tuple(positive_int(job['count'], f"{job['name']}.count") for job in jobs)
    if sum(totals) > 200 or len(candidates) > 100:
        raise SearchLimitError('limit exceeded (200 jobs or 100 candidates)')
    modes_count = sum(mode_count(candidate) for candidate in candidates)
    if modes_count > 100:
        raise SearchLimitError('limit exceeded (100 candidate modes)')
    pattern_count = math.prod(count + 1 for count in totals) * modes_count
    if pattern_count > 10000:
        raise SearchLimitError('pattern enumeration limit exceeded (10000)')
    modes = expand_candidates(candidates, names)
    budget = Budget()
    quotas = data.get('quotas', {})
    if not isinstance(quotas, dict):
        raise ValueError('quotas must be an object')
    quota_names = tuple(sorted(quotas))
    limits = tuple(nonnegative_int(quotas[q], f'quota {q}') for q in quota_names)
    accepted, rejected = [], []
    physical_ids = {candidate['id']: index for index, candidate in enumerate(candidates)}
    lower_rates = [None] * len(names)
    for candidate, workers, diagnostics in modes:
        cid = candidate['id']
        market = candidate['market']
        if market == 'spot':
            if not any(row['candidate'] == cid for row in rejected):
                rejected.append({'candidate': cid, 'reason': 'Spot interruption makes it unsafe for a hard deadline'})
            continue
        if market != 'on_demand':
            raise ValueError(f'{cid}.market must be on_demand or spot')
        slots = positive_int(candidate['slots_per_instance'], f'{cid}.slots_per_instance')
        maximum = positive_int(candidate['max_instances'], f'{cid}.max_instances')
        price = number(candidate['price_per_hour'], f'{cid}.price_per_hour')
        startup = number(candidate.get('startup_seconds', 0), f'{cid}.startup_seconds')
        if number(candidate.get('fixed_cost', 0), f'{cid}.fixed_cost') != 0:
            raise ValueError(f'{cid}.fixed_cost is unsupported; use top-level fixed_cost')
        teardown = number(candidate.get('teardown_seconds', 0), f'{cid}.teardown_seconds')
        minimum = number(candidate.get('minimum_billable_seconds', 0), f'{cid}.minimum_billable_seconds')
        quantum = number(candidate.get('billing_quantum_seconds', 1), f'{cid}.billing_quantum_seconds', strict=True)
        usage = candidate.get('quota_usage', {})
        if not isinstance(usage, dict) or set(usage) - set(quota_names):
            raise ValueError(f'{cid}.quota_usage has unknown quota names')
        quota_use = tuple(nonnegative_int(usage.get(q, 0), f'{cid}.quota_usage.{q}') for q in quota_names)
        times = candidate['seconds_per_job']
        if set(times) != set(names):
            raise ValueError(f'{cid}.seconds_per_job must match job names exactly')
        durations = tuple(number(times[name], f'{cid}.{name}', strict=True) * multiplier for name in names)
        for j, duration in enumerate(durations):
            rate = duration * price / (slots * 3600)
            lower_rates[j] = rate if lower_rates[j] is None else min(lower_rates[j], rate)
        patterns = []
        for counts in product(*(range(n + 1) for n in totals)):
            budget.step()
            if not any(counts):
                continue
            tasks = [(duration, name) for name, duration, count in zip(names, durations, counts) for _ in range(count)]
            if max(duration for duration, _ in tasks) + startup + teardown > deadline:
                continue
            makespan, lanes = minimum_makespan(tasks, slots, budget)
            elapsed = startup + makespan + teardown
            if elapsed > deadline:
                continue
            billed = math.ceil(max(elapsed, minimum) / quantum) * quantum
            patterns.append((counts, elapsed, billed, billed * price / 3600, lanes))
        accepted.append((cid, physical_ids[cid], maximum, quota_use, patterns, workers, diagnostics))
    fixed = number(data.get('fixed_cost', 0), 'fixed_cost')

    @lru_cache(maxsize=None)
    def solve(remaining, used, quota_left):
        budget.step()
        if not any(remaining):
            return (Fraction(0), ())
        best = None
        for index, (_, physical, maximum, quota_use, patterns, _, _) in enumerate(accepted):
            if used[physical] >= maximum or any(u > q for u, q in zip(quota_use, quota_left)):
                continue
            next_used = used[:physical] + (used[physical] + 1,) + used[physical + 1:]
            next_quota = tuple(q - u for q, u in zip(quota_left, quota_use))
            for counts, elapsed, billed, cost, lanes in patterns:
                budget.step()
                if any(c > r for c, r in zip(counts, remaining)):
                    continue
                rest = solve(tuple(r - c for r, c in zip(remaining, counts)), next_used, next_quota)
                if rest is not None:
                    solution = (cost + rest[0], ((index, counts, elapsed, billed, cost, lanes),) + rest[1])
                    if best is None or solution[0] < best[0]:
                        best = solution
        return best

    solution = solve(totals, (0,) * len(candidates), limits)
    result = {'status': 'optimal' if solution is not None else 'infeasible',
              'scope': 'exhaustive finite input model; deterministic supplied or modeled durations and prices',
              'currency': data.get('currency', 'USD'), 'deadline_seconds': deadline,
              'worker_scaling_diagnostics': {c['id']: d for c, w, d in modes if w is not None},
              'rejected_candidates': rejected, 'recommendation': None}
    result['lower_bound_cost'] = (fixed + sum(count * rate for count, rate in zip(totals, lower_rates))
                                  if all(rate is not None for rate in lower_rates) else None)
    if solution is not None:
        instances = []
        for i, counts, elapsed, billed, cost, lanes in solution[1]:
            instance = {'candidate': accepted[i][0], 'jobs': dict(zip(names, counts)),
                        'slots': lanes, 'elapsed_seconds': elapsed, 'billable_seconds': billed, 'cost': cost}
            if accepted[i][5] is not None:
                instance['workers_by_class' if isinstance(accepted[i][5], dict) else 'workers'] = accepted[i][5]
            instances.append(instance)
        result['recommendation'] = {'estimated_cost': solution[0] + fixed, 'fixed_cost': fixed,
                                    'instances': instances}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    try:
        with args.input.open(encoding='utf-8') as file:
            result = optimize(json.load(file, parse_float=Fraction))
        print(json.dumps(result, indent=2, allow_nan=False, default=json_fraction))
    except (SearchLimitError, MemoryError, RecursionError) as exc:
        parser.exit(2, f'Unknown: search incomplete: {exc}\n')
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.exit(2, f'Invalid planning input: {exc}\n')
    return 0 if result['status'] == 'optimal' else 1


if __name__ == '__main__':
    raise SystemExit(main())
