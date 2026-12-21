"""計画ページの 5. の基準で判定する（agg/final.csv.gz → agg/judge.csv, agg/per_graph.csv）。

失敗 = basin_best > そのグラフの全実行の最良 × 1.03。温度は 100〜131 / 132〜163 の片方で選び、もう片方で評価して平均する。
温度の選び方は計画に書いていないので、平均 basin_best が最小の温度を主とし、失敗率で選んだ場合も select=fail として出す。
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

A = Path(__file__).resolve().parent / "agg"
d = pd.read_csv(A / "final.csv.gz")
key = ["n", "d", "graph_seed"]
d["floor"] = d.groupby(key).basin_best.transform("min")
d["fail"] = (d.basin_best > d.floor * 1.03).astype(float)
d["hit"] = (d.basin_best <= d.floor + 1e-6).astype(float)
m = d[d.phase == "main"].copy(); m["half"] = (m.seed >= 132).astype(int)
c = m.groupby(key + ["method", "x", "half"])[["basin_best", "fail", "hit", "elapsed_ms"]].mean().reset_index()
out = []
for (n, dd, g, meth), t in c.groupby(key + ["method"]):
    for sel in ("mean", "fail"):
        ev = []
        for h in (0, 1):
            tr = t[t.half == h].sort_values(["basin_best", "x"] if sel == "mean" else ["fail", "basin_best", "x"])
            ev.append(t[(t.half == 1 - h) & (t.x == tr.iloc[0].x)].iloc[0])
        e = pd.DataFrame(ev)
        out.append(dict(n=n, d=dd, graph_seed=g, method=meth, select=sel, mean=e.basin_best.mean(), fail=e.fail.mean(), hit=e.hit.mean(), sec=e.elapsed_ms.mean() / 1000))
p = pd.DataFrame(out)
eo = d[d.phase == "eo"].groupby(key).agg(mean=("basin_best", "mean"), fail=("fail", "mean"), hit=("hit", "mean"), sec=("elapsed_ms", lambda s: s.mean() / 1000)).reset_index()
p = pd.concat([p] + [eo.assign(method="eo", select=s) for s in ("mean", "fail")], ignore_index=True)
p.to_csv(A / "per_graph.csv", index=False, lineterminator="\n", float_format="%.6g")
rows = []
for (sel, n, dd), t in p.groupby(["select", "n", "d"]):
    b = t[t.method == "none"].set_index("graph_seed")
    for meth in ("twohop", "refpull", "stun", "eo"):
        s = t[t.method == meth].set_index("graph_seed")
        r = dict(select=sel, n=n, d=dd, method=meth, fail_none=b.fail.mean(), fail=s.fail.mean(), mean_none=b["mean"].mean(), mean=s["mean"].mean(), hit_none=b.hit.mean(), hit=s.hit.mean(), sec_none=b.sec.mean(), sec=s.sec.mean())
        for lab, x in (("dfail", s.fail - b.fail), ("rel", (s["mean"] / b["mean"] - 1) * 100)):
            h = stats.t.ppf(.975, 7) * x.std(ddof=1) / np.sqrt(8)
            r |= {lab: x.mean(), lab + "_lo": x.mean() - h, lab + "_hi": x.mean() + h, lab + "_better": int((x < 0).sum()), lab + "_p": stats.ttest_1samp(x, 0).pvalue if x.std() > 0 else 1.0}
        k = r["dfail_better"]
        r["verdict"] = "効く" if k >= 6 and r["dfail_hi"] < 0 else "効かない" if k <= 1 or r["dfail_lo"] <= 0 <= r["dfail_hi"] else "一部だけ" if k <= 5 else "判定外"
        rows.append(r)
r = pd.DataFrame(rows); r.to_csv(A / "judge.csv", index=False, lineterminator="\n", float_format="%.6g")
if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for sel in ("mean", "fail"):
        print(sel); print(r[r["select"] == sel].drop(columns=["select"]).round(3).to_string(index=False))
