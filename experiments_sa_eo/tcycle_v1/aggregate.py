"""results.jsonl を 1実行1行の agg/final.csv.gz にまとめる（実験3の定温SA・平滑化D・EO の行も加える）。

    python aggregate.py <結果の親>
"""
import csv, gzip, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLS = ["phase", "n", "d", "graph_seed", "max_steps", "method", "param", "x", "seed", "basin_best", "elapsed_ms"]


def one(path):
    rows, tr = [], {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); g, s = r["graph"], dict(r["smoother"]); kind = s.pop("kind")
        key = (path.parent.name.split("_")[0], g["n"], int(g["d"]), g["seed"], r["steps"][-1], kind,
               " ".join(f"{k}={v}" for k, v in s.items()) if kind != "stun" else "s=0.07", r["theta"])
        rows.append(key + (r["seed"], r["basin_best"][-1], round(r["elapsed_ms"], 3)))
        t = tr.setdefault(key, [0, r["steps"], [0.0] * len(r["steps"])]); t[0] += 1
        for i, v in enumerate(r["basin_best"]): t[2][i] += v
    return rows, [k + (st, v / c, c) for k, (c, steps, tot) in tr.items() for st, v in zip(steps, tot)]


def write(name, cols, rows):
    (HERE / "agg").mkdir(exist_ok=True)
    with io.TextIOWrapper(gzip.GzipFile(filename="", fileobj=open(HERE / "agg" / name, "wb"), mode="wb", mtime=0), encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(cols); w.writerows(sorted(rows, key=lambda r: tuple(map(str, r))))


if __name__ == "__main__":
    files = sorted(p for p in Path(sys.argv[1]).glob("*/results.jsonl") if p.parent.name.split("_")[0] in ("pre", "main", "long", "sparse", "scan5"))
    rows, tr = [], []
    with ProcessPoolExecutor(4) as ex:
        for a, b in ex.map(one, files): rows += a; tr += b
    for r in csv.DictReader(gzip.open(HERE.parent / "smoothing_neighbor_v1/agg/final.csv.gz", "rt", encoding="utf-8")):
        if r["phase"] in ("main", "eo") and r["method"] in ("none", "stun", "eo"):
            rows.append(("exp3", int(r["n"]), int(r["d"]), int(r["graph_seed"]), 10**8, r["method"], "s=0.07" if r["method"] == "stun" else "", float(r["x"]), int(r["seed"]), float(r["basin_best"]), float(r["elapsed_ms"])))
    for r in csv.DictReader(gzip.open(HERE.parent / "smoothing_neighbor_v1/agg/trace_mean.csv.gz", "rt", encoding="utf-8")):
        if r["phase"] in ("main", "eo") and r["method"] in ("none", "stun", "eo"):
            tr.append(("exp3", int(r["n"]), int(r["d"]), int(r["graph_seed"]), 10**8, r["method"], "", float(r["x"]), int(r["step"]), float(r["basin_best_mean"]), int(r["count"])))
    write("final.csv.gz", COLS, rows)
    write("trace_mean.csv.gz", COLS[:8] + ["step", "basin_best_mean", "count"], [t for t in tr if t[0] != "pre"])
    print("runs", len(rows))
