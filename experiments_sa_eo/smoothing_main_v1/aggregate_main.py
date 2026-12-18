"""本実験 v1 の全 results.jsonl を 1 組の final.csv.gz / trace_mean.csv.gz にまとめる（標準ライブラリのみ）。

    python aggregate_main.py <結果ディレクトリ>

列と集計方法は ../smoothing_pilot_v1/aggregate.py と同じ。出力は agg/。specs/stage2_meta.json も agg/ に写す。
"""
import csv
import gzip
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "agg"
_spec = importlib.util.spec_from_file_location("pilot_aggregate", HERE.parent / "smoothing_pilot_v1" / "aggregate.py")
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def gz_writer(path):
    """mtime=0 にして、同じ入力なら同じバイト列になるようにする。"""
    return io.TextIOWrapper(gzip.GzipFile(filename="", fileobj=open(path, "wb"), mode="wb", mtime=0),
                            encoding="utf-8", newline="")


def main():
    src = Path(sys.argv[1])
    files = [p for pat in ("s1_none_*", "s2_abc_*", "s2_d_*") for p in sorted(src.glob(pat + "/results.jsonl"))]
    assert len(files) == 12, files
    OUT.mkdir(exist_ok=True)
    sums, keys = {}, set()
    with gz_writer(OUT / "final.csv.gz") as ff:
        w = csv.writer(ff)
        w.writerow(pilot.COND_FIELDS + ["seed", "basin_best", "basin_cur", "f_best", "f_cur",
                                        "size_diff", "applied", "elapsed_ms"])
        for p in files:
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                assert r["key"] not in keys, r["key"]
                keys.add(r["key"])
                c = pilot.cond_of(r)
                w.writerow(list(c) + [r["seed"]] + [r[k][-1] for k in (
                    "basin_best", "basin_cur", "f_best", "f_cur", "size_diff", "applied")] + [r["elapsed_ms"]])
                s = sums.setdefault(c, {"steps": r["steps"], "seeds": set(), "v": [[0.0] * len(r["steps"]) for _ in range(3)]})
                assert s["steps"] == r["steps"]
                s["seeds"].add(r["seed"])
                for acc, k in zip(s["v"], ("basin_best", "basin_cur", "f_best")):
                    for i, x in enumerate(r[k]):
                        acc[i] += x
    with gz_writer(OUT / "trace_mean.csv.gz") as ft:
        w = csv.writer(ft)
        w.writerow(pilot.COND_FIELDS + ["count", "step", "basin_best_mean", "basin_cur_mean", "f_best_mean"])
        for c, s in sums.items():
            assert s["seeds"] == set(range(32)), c
            for i, st in enumerate(s["steps"]):
                w.writerow(list(c) + [32, st] + [acc[i] / 32 for acc in s["v"]])
    shutil.copyfile(src / "specs" / "stage2_meta.json", OUT / "stage2_meta.json")
    print(f"{len(keys)} jobs, {len(sums)} conditions -> {OUT}")


if __name__ == "__main__":
    main()
