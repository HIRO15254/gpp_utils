"""平滑化パイロットの results.jsonl を、持ち運びやすい小さな CSV 2 本と gzip にまとめる（標準ライブラリのみ）。

使い方:
    python experiments_sa_eo/smoothing_pilot_v1/aggregate.py <results.jsonl> <出力ディレクトリ>

出力:
    final.csv        1 ジョブ 1 行。最終計測点の値（basin_best, basin_cur, f_best, f_cur, size_diff, applied）と elapsed_ms
    trace_mean.csv   条件（seed 以外が同じジョブ）× 計測点ごとの平均（basin_best, basin_cur, f_best）と件数
    results.jsonl.gz 元の results.jsonl をそのまま gzip したもの
"""

from __future__ import annotations

import csv
import gzip
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

COND_FIELDS = [
    "graph_kind", "d", "n", "graph_seed", "neighborhood", "solver",
    "theta", "temperature", "tau", "smoother", "param",
]


def smoother_param(sm: dict) -> tuple[str, str]:
    kind = sm.get("kind", "none")
    params = {k: v for k, v in sm.items() if k != "kind"}
    if not params:
        return kind, ""
    if len(params) == 1:
        return kind, str(next(iter(params.values())))
    return kind, json.dumps(params, sort_keys=True)


def cond_of(r: dict) -> tuple:
    g = r["graph"]
    kind, param = smoother_param(r.get("smoother", {"kind": "none"}))
    return (
        g["kind"], g["d"], g["n"], g["seed"], r["neighborhood"], r.get("solver", "sa"),
        "" if r.get("theta") is None else r["theta"],
        "" if r.get("temperature") is None else r["temperature"],
        "" if r.get("tau") is None else r["tau"],
        kind, param,
    )


def main() -> int:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    sums: dict[tuple, dict] = {}
    steps_of: dict[tuple, list] = {}
    n_jobs = 0
    with src.open(encoding="utf-8") as f, (out / "final.csv").open("w", newline="", encoding="utf-8") as ff:
        w = csv.writer(ff)
        w.writerow(COND_FIELDS + ["seed", "basin_best", "basin_cur", "f_best", "f_cur",
                                  "size_diff", "applied", "elapsed_ms"])
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_jobs += 1
            c = cond_of(r)
            w.writerow(list(c) + [r["seed"], r["basin_best"][-1], r["basin_cur"][-1], r["f_best"][-1],
                                  r["f_cur"][-1], r["size_diff"][-1], r["applied"][-1], r["elapsed_ms"]])
            s = sums.get(c)
            if s is None:
                k = len(r["steps"])
                s = {"n": 0, "bb": [0.0] * k, "bc": [0.0] * k, "fb": [0.0] * k}
                sums[c] = s
                steps_of[c] = r["steps"]
            s["n"] += 1
            for i in range(len(r["steps"])):
                s["bb"][i] += r["basin_best"][i]
                s["bc"][i] += r["basin_cur"][i]
                s["fb"][i] += r["f_best"][i]
    with (out / "trace_mean.csv").open("w", newline="", encoding="utf-8") as ft:
        w = csv.writer(ft)
        w.writerow(COND_FIELDS + ["count", "step", "basin_best_mean", "basin_cur_mean", "f_best_mean"])
        for c, s in sums.items():
            n = s["n"]
            for i, st in enumerate(steps_of[c]):
                w.writerow(list(c) + [n, st, s["bb"][i] / n, s["bc"][i] / n, s["fb"][i] / n])
    with src.open("rb") as fi, gzip.open(out / "results.jsonl.gz", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    print(f"{n_jobs} jobs, {len(sums)} conditions -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
