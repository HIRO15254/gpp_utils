"""results.jsonl と EO の書き出しから、1実行1行の agg/final.csv.gz と計測点ごとの平均 agg/trace_mean.csv.gz を作る。

    python aggregate.py <結果ディレクトリ（out と eo_export の親）>
"""
import csv, glob, gzip, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLS = ["phase", "n", "d", "graph_seed", "method", "param", "x", "seed", "basin_best", "basin_cur", "f_best", "f_cur", "elapsed_ms"]


def one(path):
    phase = Path(path).parent.name.split("_")[0]
    rows, sums = [], {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        g, sm = r["graph"], dict(r["smoother"])
        kind = sm.pop("kind")
        key = (phase, g["n"], int(g["d"]), g["seed"], kind, next(iter(sm.values()), ""), r["theta"])
        rows.append(key + (r["seed"], r["basin_best"][-1], r["basin_cur"][-1], r["f_best"][-1], r["f_cur"][-1], r["elapsed_ms"]))
        s = sums.setdefault(key, [0, r["steps"], [0.0] * len(r["steps"])])
        s[0] += 1
        for i, v in enumerate(r["basin_best"]):
            s[2][i] += v
    return rows, sums


def gz(path):
    return io.TextIOWrapper(gzip.GzipFile(filename="", fileobj=open(path, "wb"), mode="wb", mtime=0), encoding="utf-8", newline="")


def main():
    src = Path(sys.argv[1])
    (HERE / "agg").mkdir(exist_ok=True)
    files = sorted(glob.glob(str(src / "out" / "scan_*" / "results.jsonl")) + glob.glob(str(src / "out" / "main_*" / "results.jsonl")))
    rows, traces = [], []
    with ProcessPoolExecutor(8) as ex:
        for r, sums in ex.map(one, files):
            rows += r
            for k, (c, steps, tot) in sums.items():
                traces += [k + (st, t / c, c) for st, t in zip(steps, tot)]
    cond = {}
    for d in sorted((src / "eo_export").iterdir()):
        for r in csv.DictReader(open(d / "runs.tsv", encoding="utf-8"), delimiter="\t"):
            assert r["status"] == "completed", r
            k = ("eo", int(r["node_count"]), int(float(r["expected_degree"])), int(r["graph_seed"]), "eo", "", float(r["tau"]))
            cond[r["condition_id"]] = k
            rows.append(k + (int(r["seed"]), float(r["final_basin_real_from_best"]), float(r["final_basin_real_from_real"]),
                             float(r["best_real"]), float(r["final_real"]), float(r["elapsed_ms"])))
        sums = {}
        for r in csv.DictReader(open(d / "traces.tsv", encoding="utf-8"), delimiter="\t"):
            s = sums.setdefault((cond[r["condition_id"]], int(r["step"])), [0.0, 0])
            s[0] += float(r["basin_real_from_best"]); s[1] += 1
        traces += [k + (st, t / c, c) for (k, st), (t, c) in sums.items()]
    for name, cols, data in [("final", COLS, rows), ("trace_mean", COLS[:7] + ["step", "basin_best_mean", "count"], traces)]:
        with gz(HERE / "agg" / f"{name}.csv.gz") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(cols); w.writerows(sorted(data, key=lambda r: tuple(map(str, r[:8]))))
    print("runs", len(rows), "trace rows", len(traces))


if __name__ == "__main__":
    main()
