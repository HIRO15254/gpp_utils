"""レポート用の図。agg/ と ../smoothing_main_v1/agg/ から figs/ に出力する。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "smoothing_main_v1" / "analysis"))
import gpp_style as gs
OUT = H / "figs"
CONDS = [(2000, 10), (2000, 20), (2000, 40), (1000, 40), (4000, 40), (4000, 80)]
M = {"twohop": ("平滑化B", "#118c8c"), "refpull": ("平滑化C", "#d9661a"), "stun": ("平滑化D", "#8e1230")}
p = pd.read_csv(H / "agg/per_graph.csv"); p = p[p["select"] == "mean"].set_index(["n", "d", "method", "graph_seed"])["mean"]
j = pd.read_csv(H / "agg/judge.csv"); j = j[j["select"] == "mean"].set_index(["n", "d", "method"])


def rel(n, d, m):
    return ((p[n, d, m] / p[n, d, "none"] - 1) * 100).to_numpy()


def draw(ax, m, col):
    for i, (n, d) in enumerate(CONDS):
        r = j.loc[(n, d, m)]
        ax.scatter(i + np.linspace(-.24, .24, 8), rel(n, d, m), s=13, color=col, alpha=.4, lw=0)
        ax.errorbar(i, r.rel, [[r.rel - r.rel_lo], [r.rel_hi - r.rel]], fmt="D", ms=5, color=col, capsize=3, lw=1.6, zorder=3)
    ax.axhline(0, color=gs.BLACK, lw=1)
    ax.set_xticks(range(6), [f"{n}\n{d}" for n, d in CONDS]); ax.grid(axis="x", visible=False)


# 図1: 条件ごとの効果
fig, ax = gs.plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
for a, (m, (name, col)) in zip(ax, M.items()):
    draw(a, m, col); a.set_title(name, loc="left"); a.set_xlabel("上段 N、下段 D")
ax[0].set_ylabel("定温SA からの差 [%]（負が改善）")
fig.tight_layout(); gs.save(fig, OUT, "effect_by_condition")

# 図2: 同じグラフでの測り直し
old = pd.read_csv(H.parent / "smoothing_main_v1/agg/final.csv.gz")
old = old[(old.graph_kind == "geometric") & (old.neighborhood == "flip")]
new = pd.read_csv(H / "agg/final.csv.gz"); new = new[(new.phase == "main") & (new.n == 2000) & (new.d == 40) & (new.graph_seed == 0)]
fig, a = gs.single((5.6, 3.4))
pts = [("none", 1.10, "定温SA", gs.BLACK), ("twohop", 1.10, *M["twohop"]), ("refpull", 1.10, *M["refpull"]), ("stun", 1.05, *M["stun"])]
for i, (m, t, name, col) in enumerate(pts):
    o = old[(old.smoother == m) & (old.theta == t)]
    if m != "none":
        o = o[np.isclose(o.param.astype(float), {"twohop": .05, "refpull": .01, "stun": 3.546e-5}[m], rtol=.03)]
    q = new[(new.method == m) & (new.x == t)]
    assert len(o) == 32 and len(q) == 64, (m, len(o), len(q))
    print(m, o.basin_best.mean(), q.basin_best.mean(), q.basin_best.sem())
    a.errorbar(i - .12, o.basin_best.mean(), 1.96 * o.basin_best.sem(), fmt="o", mfc="white", color=col, capsize=3)
    a.errorbar(i + .12, q.basin_best.mean(), 1.96 * q.basin_best.sem(), fmt="o", color=col, capsize=3)
a.plot([], [], "o", mfc="white", color="#555", label="実験2（32実行）"); a.plot([], [], "o", color="#555", label="実験3（新しいシードの64実行）")
a.legend(loc="upper right"); a.set_xticks(range(4), [x[2] for x in pts]); a.set_ylabel(gs.YL["best"]); a.grid(axis="x", visible=False)
gs.save(fig, OUT, "retest_seed0")

# 図3: Θ に対する応答（グラフ8本の平均）
meta = json.loads((H / "agg/scan_meta.json").read_text())
d = pd.read_csv(H / "agg/final.csv.gz"); d = d[d.phase == "main"].copy()
d["off"] = [round(x - meta[f"n{n}_d{k}_g{g}"]["theta_star"], 2) for x, n, k, g in zip(d.x, d.n, d.d, d.graph_seed)]
t = d.groupby(["n", "d", "method", "off"]).basin_best.mean()
eo = pd.read_csv(H / "agg/final.csv.gz"); eo = eo[eo.phase == "eo"].groupby(["n", "d"]).basin_best.mean()
fig, ax = gs.grid(2, 3, panel=(3.3, 2.7))
for a, (n, k) in zip(ax.flat, CONDS):
    for m, (name, col) in M.items():
        s = t[n, k, m]; a.plot(s.index, s, "-o", ms=3, color=col, label=name, lw=1.3)
    s = t[n, k, "none"]; a.plot(s.index, s, "-o", ms=3, color=gs.BLACK, lw=2.2, label="定温SA")
    a.axhline(eo[n, k], color=gs.COLOR["eo"], ls="--", lw=1.4, label="EO")
    lo = min(eo[n, k], t[n, k].min()); hi = t[n, k, "none"].max() * 1.05
    a.set_ylim(lo - .06 * (hi - lo), hi); a.set_xticks([-.1, 0, .1]); gs.label_nd(a, n, k)
gs.grid_labels(ax, "Θ − Θ*", gs.YL["best"])
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.0))
gs.save(fig, OUT, "response_mean")

# 図4: EO との比較
fig, a = gs.single((6.2, 3.4))
for m, name, col, dx in [("stun", "平滑化D", M["stun"][1], -.13), ("eo", "EO", gs.COLOR["eo"], .13)]:
    r = j.loc[[(n, k, m) for n, k in CONDS]]
    a.errorbar(np.arange(6) + dx, r.rel, [r.rel - r.rel_lo, r.rel_hi - r.rel], fmt="o", color=col, capsize=3, label=name)
a.axhline(0, color=gs.BLACK, lw=1); a.set_xticks(range(6), [f"{n}\n{k}" for n, k in CONDS]); a.set_xlabel("上段 N、下段 D")
a.set_ylabel("定温SA からの差 [%]"); a.legend(loc="lower right"); a.grid(axis="x", visible=False)
gs.save(fig, OUT, "vs_eo")
