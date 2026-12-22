"""予備走査の要約と ratio の選択。各 D で、ratio ごとに最もよい最終温度での平均を、
実験3の定温SA（同じグラフシード0、実行シード100〜163、Θ*）の平均で割り、3つの D で平均して最小の ratio を選ぶ。

    python choose_prescan.py <結果の親>
"""
import json, statistics as st, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]); rows = []
for p in root.glob("pre_geocool_*/results.jsonl"):
    for line in open(p, encoding="utf-8"):
        r = json.loads(line); rows.append(dict(d=int(r["graph"]["d"]), ratio=r["smoother"]["ratio"], theta=round(r["theta"], 2), v=r["basin_best"][-1]))
t = pd.DataFrame(rows)
meta = json.loads((HERE.parent / "smoothing_neighbor_v1/agg/scan_meta.json").read_text(encoding="utf-8"))
ex3 = pd.read_csv(HERE.parent / "smoothing_neighbor_v1/agg/final.csv.gz")
sa = {d: ex3[(ex3.phase == "main") & (ex3.method == "none") & (ex3.n == 2000) & (ex3.d == d) & (ex3.graph_seed == 0) & ((ex3.x - meta[f"n2000_d{d}_g0"]["theta_star"]).abs() < 1e-9)].basin_best.mean() for d in (10, 20, 40)}
from make_specs import PRE_THETA  # noqa: E402
t["off"] = (t.theta - t.d.map(PRE_THETA)).round(2)
m = t.groupby(["d", "ratio", "off"]).v.agg(["mean", "count"]).reset_index()
print(m.pivot_table(index=["d", "off"], columns="ratio", values="mean").round(1).to_string())
b = m.loc[m.groupby(["d", "ratio"])["mean"].idxmin()].copy(); b["rel_sa"] = b.apply(lambda r: r["mean"] / sa[r.d] - 1, axis=1) * 100
print(b.round(2).to_string(index=False)); print("SA", {d: round(v, 1) for d, v in sa.items()})
s = b.groupby("ratio").rel_sa.mean().sort_values(); print(s.round(2).to_string())
print("best ratio", s.index[0], "offs chosen at", b[b.ratio == s.index[0]][["d", "off"]].to_dict("records"))
