"""幾何冷却の結果を 1実行1行の agg/final.csv.gz にまとめ、tcycle_v1 の集計（定温SA・平滑化D・EO・徐冷・サーマルサイクリング）を加える。

    python aggregate.py <結果の親>
"""
import csv, gzip, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TC = HERE.parent / "tcycle_v1"
sys.path.insert(0, str(TC))
import aggregate as base  # noqa: E402

base.HERE = HERE

if __name__ == "__main__":
    files = sorted(p for p in Path(sys.argv[1]).glob("*/results.jsonl") if p.parent.name.split("_")[0] in ("pre", "main", "long"))
    rows, tr = [], []
    with ProcessPoolExecutor(4) as ex:
        for a, b in ex.map(base.one, files): rows += a; tr += b
    for name, out in (("final.csv.gz", rows), ("trace_mean.csv.gz", tr)):
        for r in csv.reader(gzip.open(TC / "agg" / name, "rt", encoding="utf-8")):
            if r[0] in ("main", "exp3", "sparse", "long"):
                out.append(tuple(r))
    norm = lambda rs: [tuple(str(x) for x in r) for r in rs]  # noqa: E731
    base.write("final.csv.gz", base.COLS, norm(rows))
    base.write("trace_mean.csv.gz", base.COLS[:8] + ["step", "basin_best_mean", "count"], norm(t for t in tr if t[0] != "pre"))
    print("runs", len(rows))
