"""予備走査のまとめ: 設定（強さ）ごと・Θ* からのずれごとに、最終の basin_best の平均と最良到達数を出す。

    python choose_prescan.py <結果の親>
"""
import json, sys
from pathlib import Path
import pandas as pd

TS = {5: -0.10, 10: 0.35, 20: 0.80, 40: 1.10}
rows = []
for p in Path(sys.argv[1]).glob("pre_*/results.jsonl"):
    for line in open(p, encoding="utf-8"):
        r = json.loads(line); s = dict(r["smoother"]); k = s.pop("kind"); d = int(r["graph"]["d"])
        rows.append((d, k, " ".join(f"{a}={b}" for a, b in s.items()), round(r["theta"] - TS[d], 2), r["seed"], r["basin_best"][-1], r["elapsed_ms"] / 1000))
t = pd.DataFrame(rows, columns="d method param off seed best sec".split())
if __name__ == "__main__":
    t["hit"] = t.best <= t.groupby("d").best.transform("min") + 1e-6
    a = t.groupby(["d", "method", "param", "off"]).agg(mean=("best", "mean"), hit=("hit", "sum"), n=("best", "size"), sec=("sec", "mean")).reset_index()
    pd.set_option("display.width", 200)
    print("best per d:", t.groupby("d").best.min().to_dict())
    for d, u in a.groupby("d"):
        print(f"D={d}"); print(u.pivot(index=["method", "param"], columns="off", values="mean").round(1).to_string())
        print(u.sort_values("mean").head(6).round(2).to_string(index=False))
    b = a.loc[a.groupby(["d", "method", "param"])["mean"].idxmin()]
    b["rel"] = (b["mean"] / b.groupby("d")["mean"].transform("min") - 1) * 100
    print(b.pivot(index=["method", "param"], columns="d", values="rel").round(1).assign(avg=lambda x: x.mean(axis=1)).sort_values("avg").to_string())
