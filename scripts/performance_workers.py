#!/usr/bin/env python3
"""Time a fixed gpp shard on a fixed CPU set; verify every fresh-root run."""
import argparse
import ctypes
import json
import os
import platform
import re
import subprocess
from pathlib import Path

from performance_cli import invoke, sha256, signature_for_files


def pin(mask):
    if mask <= 0:
        raise ValueError('CPU mask must be positive')
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        process = ctypes.c_void_p(-1)
        allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        if mask & ~allowed.value:
            raise ValueError('requested CPUs outside the process affinity mask')
        if not kernel.SetProcessAffinityMask(process, ctypes.c_size_t(mask)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        cpus = {i for i in range(mask.bit_length()) if mask >> i & 1}
        if not cpus <= os.sched_getaffinity(0):
            raise ValueError('requested CPUs outside the process affinity mask')
        os.sched_setaffinity(0, cpus)


def archived_signature(binary, spec, root):
    """Read only the condition/seed pairs in this shard, not the whole archive."""
    jobs = json.loads(subprocess.check_output([binary, 'plan', spec, '--json']))['jobs']
    rows = []
    for job in jobs:
        cid, seed = job['condition_id'], job['seed']
        if not re.fullmatch(r'[0-9a-f]{64}', cid) or type(seed) is not int or seed < 0:
            raise ValueError('invalid condition or seed in compiled plan')
        rows.append((cid, seed, root / 'runs' / cid / f'seed_{seed}.json'))
    if not rows or len(set(rows)) != len(rows):
        raise ValueError('expected unique jobs in a nonempty shard')
    return signature_for_files(root, rows)['signature']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--cpu-mask', type=lambda value: int(value, 0), required=True)
    p.add_argument('--workers', type=int, nargs='+', required=True)
    p.add_argument('--repeats', type=int, default=4)
    reference = p.add_mutually_exclusive_group(required=True)
    reference.add_argument('--expect-signature', help='trusted normalized batch SHA-256')
    reference.add_argument('--reference-root', type=Path, help='read-only historical gpp root')
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if min(args.workers) < 1 or len(set(args.workers)) != len(args.workers) or args.repeats < 2:
        p.error('use distinct positive worker counts and at least two repeats')
    if args.out.exists():
        p.error('output already exists')
    pin(args.cpu_mask)
    binary, spec = args.binary.resolve(strict=True), args.spec.resolve(strict=True)
    expected = args.expect_signature or archived_signature(binary, spec, args.reference_root)
    samples = {w: [] for w in args.workers}
    order = []
    # Warm each mode; reverse alternating sweeps to balance linear clock drift.
    for trial in range(-1, args.repeats):
        workers = args.workers[::-1] if trial % 2 else args.workers
        for w in workers:
            rec = invoke(binary, spec, w)
            if rec['result']['signature'] != expected:
                raise ValueError(f'output mismatch at {w} workers, trial {trial}')
            if trial >= 0:
                order.append(w)
                samples[w].append(rec['elapsed_ns'] / 1_000_000_000)
    payload = {'binary_sha256': sha256(binary), 'spec_sha256': sha256(spec),
               'platform': platform.platform(), 'cpu_mask': hex(args.cpu_mask),
               'signature': expected, 'completed': rec['result']['completed'],
               'order': order, 'samples_seconds': samples}
    with args.out.open('x', encoding='utf-8') as output:
        json.dump(payload, output, indent=2)
        output.write('\n')
    print(json.dumps(samples))


if __name__ == '__main__':
    main()
