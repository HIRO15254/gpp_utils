"""「探索の進み方」図の縦軸を線形にした確認用の版（全範囲と 10^6 ステップ以降の拡大）。"""
import sys
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "smoothing_main_v1" / "analysis"))
import gpp_style as gs
OUT = H / "figs_linear"
CONDS = [(2000, 10), (2000, 20), (2000, 40), (1000, 40), (4000, 40), (4000, 80)]
M = [("none", "定温SA", gs.BLACK), ("stun", "平滑化D", "#8e1230"), ("cool", "徐冷", "#d9661a"),
     ("tcycle", "サーマルサイクリング", "#118c8c"), ("eo", "EO", gs.COLOR["eo"])]
t = pd.read_csv(H / "agg" / "trace_mean.csv.gz"); t = t[t.phase.isin(["main", "exp3"])]


def curve(v):
    f = v[v.step == v.step.max()]; best = f.loc[f.groupby("graph_seed").basin_best_mean.idxmin()][["graph_seed", "x"]]
    w = v.merge(best, on=["graph_seed", "x"]).groupby("step").basin_best_mean.mean()
    return w[w.index > 0]


for suffix, skip in [("", set()), ("_nocool", {"cool"})]:
  for name, lo in [("process_linear", 0), ("process_linear_zoom", 10**6)]:
    fig, ax = gs.grid(2, 3, panel=(3.3, 2.7))
    for a, (n, d) in zip(ax.flat, CONDS):
        u = t[(t.n == n) & (t.d == d)]; ys = []
        for m, lab, col in M:
            v = u[u.method == m]
            if v.empty or m in skip: continue
            w = curve(v); w = w[w.index >= lo]; ys.append(w)
            a.plot(w.index, w, color=col, lw=2.0 if m == "none" else 1.4, label=lab)
        gs.log_steps(a)
        if lo: a.set_xlim(lo, 10**8)
        y = pd.concat(ys); pad = (y.max() - y.min()) * 0.04; a.set_ylim(y.min() - pad, y.max() + pad)
        gs.label_nd(a, n, d)
    gs.grid_labels(ax, gs.XL_STEP, gs.YL["best"])
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.0))
    fig.savefig(OUT / f"{name}{suffix}.png", dpi=200, bbox_inches="tight")
