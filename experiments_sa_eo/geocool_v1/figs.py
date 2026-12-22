"""幾何冷却 v1 の図（tcycle_v1/figs.py に幾何冷却を加えたもの）。agg/ から figs/ に出力する。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "smoothing_main_v1" / "analysis"))
import gpp_style as gs
OUT, A = H / "figs", H / "agg"
CONDS = [(2000, 5), (2000, 10), (2000, 20), (2000, 40), (1000, 40), (4000, 40), (4000, 80)]
M = {"stun": ("平滑化D", "#8e1230"), "cool": ("線形徐冷", "#e8a46a"), "geocool": ("幾何冷却", "#d9661a"), "tcycle": ("サーマルサイクリング", "#118c8c"), "eo": ("EO", gs.COLOR["eo"])}
j = pd.read_csv(A / "judge.csv"); p = pd.read_csv(A / "per_graph.csv")


def xt(a, conds):
    a.set_xticks(range(len(conds)), [f"{n}\n{d}" for n, d in conds]); a.set_xlabel("上段 N、下段 D"); a.grid(axis="x", visible=False)


# 図1: 定温SA からの差（グラフごとの点・平均・95%CI）
fig, a = gs.single((7.6, 3.8)); seen = set()
for k, (m, (name, col)) in enumerate(M.items()):
    dx = (k - 2) * 0.16
    for i, (n, d) in enumerate(CONDS):
        r = j[(j.base == "none") & (j.method == m) & (j.n == n) & (j.d == d)]
        if r.empty: continue
        r = r.iloc[0]
        b = p[(p.method == "none") & (p.n == n) & (p.d == d)].set_index("graph_seed")["mean"]
        s = p[(p.method == m) & (p.n == n) & (p.d == d)].set_index("graph_seed")["mean"]
        a.scatter(np.full(len(s), i + dx), (s / b - 1) * 100, s=9, color=col, alpha=.35, lw=0)
        a.errorbar(i + dx, r.rel, [[r.rel - r.lo], [r.hi - r.rel]], fmt="o", ms=4.5, color=col, capsize=2.5, lw=1.4, label=name if name not in seen else None, zorder=3); seen.add(name)
a.axhline(0, color=gs.BLACK, lw=1); xt(a, CONDS); a.set_ylabel("定温SA からの差 [%]（負が改善）"); a.legend(loc="lower right", ncol=2)
gs.save(fig, OUT, "effect_vs_sa")

# 図2: 推移（条件ごと、グラフ8本の平均。温度は条件全体で最終値が最小のずれ／τ）
t = pd.read_csv(A / "trace_mean.csv.gz"); t = t[t.phase.isin(["main", "exp3"])]; PC = CONDS[1:]
fin = t[t.step == t.groupby(["n", "d", "method"]).step.transform("max")]
fig, ax = gs.grid(2, 3, panel=(3.3, 2.7))
for a, (n, d) in zip(ax.flat, PC):
    u = t[(t.n == n) & (t.d == d)]
    for m, (name, col) in [("none", ("定温SA", gs.BLACK))] + list(M.items()):
        v = u[u.method == m]
        if v.empty: continue
        # 各グラフで最終平均が最小の温度を選び、その推移をグラフ間で平均する
        f = v[v.step == v.step.max()]; best = f.loc[f.groupby("graph_seed").basin_best_mean.idxmin()][["graph_seed", "x"]]
        w = v.merge(best, on=["graph_seed", "x"]).groupby("step").basin_best_mean.mean()
        w = w[w.index > 0]
        a.plot(w.index, w, color=col, lw=2.0 if m == "none" else 1.4, label=name)
    gs.log_steps(a); gs.label_nd(a, n, d)
gs.grid_labels(ax, gs.XL_STEP, gs.YL["best"])
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(.5, 1.0))
gs.save(fig, OUT, "process")
