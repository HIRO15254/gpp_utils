"""幾何冷却 v1 の比較（tcycle_v1/judge.py と同じ判定に geocool を加えたもの）。温度は実行シード 100〜131 / 132〜163 の片方で選び、もう片方で評価して平均する（実験3と同じ）。
グラフ8本ごとの値を求め、定温SA・平滑化D・EO・徐冷・サーマルサイクリングからの差（平均の相対差 %）の平均と 95% 信頼区間を出す。"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

A = Path(__file__).resolve().parent / "agg"
KEY = ["n", "d", "graph_seed"]


def per_graph(t):
    """t: 1実行1行。グラフ×方法の値（EO は温度の選択なし）。"""
    t = t.copy(); t["half"] = (t.seed >= 132).astype(int)
    c = t.groupby(KEY + ["method", "x", "half"]).agg(mean=("basin_best", "mean"), hit=("hit", "mean"), sec=("elapsed_ms", lambda s: s.mean() / 1000), k=("seed", "size")).reset_index()
    out = []
    for k, u in c.groupby(KEY + ["method"]):
        ev = []
        for h in (0, 1):
            tr = u[u.half == h].sort_values(["mean", "x"])
            ev.append(u[(u.half == 1 - h) & (u.x == tr.iloc[0].x)].iloc[0])
        e = pd.DataFrame(ev); out.append(k + (e["mean"].mean(), e.hit.mean(), e.sec.mean(), e.k.sum()))
    return pd.DataFrame(out, columns=KEY + ["method", "mean", "hit", "sec", "runs"])


def compare(p, base, meths):
    rows = []
    for (n, d), t in p.groupby(["n", "d"]):
        b = t[t.method == base].set_index("graph_seed")
        for m in meths:
            s = t[t.method == m].set_index("graph_seed")
            if m == base or s.empty or b.empty: continue
            x = ((s["mean"] / b["mean"] - 1) * 100).dropna(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            rows.append(dict(n=n, d=d, base=base, method=m, mean_base=b["mean"].mean(), mean=s["mean"].mean(), rel=x.mean(), lo=x.mean() - h, hi=x.mean() + h,
                             better=int((x < 0).sum()), worse=int((x > 0).sum()), p=stats.ttest_1samp(x, 0).pvalue if x.std() > 0 else 1.0, hit_base=b.hit.mean(), hit=s.hit.mean(), sec_base=b.sec.mean(), sec=s.sec.mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    f = pd.read_csv(A / "final.csv.gz")
    f["floor"] = f.groupby(KEY).basin_best.transform("min"); f["hit"] = f.basin_best <= f.floor + 1e-6
    m = f[f.phase.isin(["main", "exp3", "sparse"])]
    p = per_graph(m); p.to_csv(A / "per_graph.csv", index=False, lineterminator="\n", float_format="%.6g")
    r = pd.concat([compare(p, b, ["none", "stun", "eo", "cool", "tcycle", "geocool"]) for b in ("none", "stun", "eo", "cool", "tcycle")])
    r.to_csv(A / "judge.csv", index=False, lineterminator="\n", float_format="%.6g")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(m.groupby(["n", "d", "method"]).size().unstack().to_string())
    for b in ("none", "eo", "cool", "tcycle"):
        print(r[(r.base == b) & (r.method.isin(["geocool"] if b != "none" else ["stun", "eo", "cool", "tcycle", "geocool"]))].drop(columns="base").round(3).to_string(index=False))
    # 選ばれた温度が流した範囲の端に寄っていないか
    q = m[m.method.isin(["cool", "tcycle", "geocool"])].groupby(KEY + ["method", "x"]).basin_best.mean().reset_index()
    q["rank"] = q.groupby(KEY + ["method"]).x.rank()
    b = q.loc[q.groupby(KEY + ["method"]).basin_best.idxmin()]
    print(b.groupby(["n", "d", "method", "rank"]).size().unstack(fill_value=0).to_string())

    # 10^9（グラフ8本×実行シード8）。温度はグラフごとに平均が最小のもの（全手法で同じ扱い）。EO は実験3の 10^8
    L = f[f.phase == "long"]
    if len(L):
        g = L.groupby(KEY + ["method", "x"]).agg(mean=("basin_best", "mean"), hit=("hit", "mean"), sec=("elapsed_ms", lambda s: s.mean() / 1000), k=("seed", "size")).reset_index()
        g = g.loc[g.groupby(KEY + ["method"])["mean"].idxmin()]
        e = p[(p.method == "eo") & p.d.isin([10, 20]) & (p.n == 2000)].assign(method="eo_1e8")
        s8 = p[p.method.isin(["none", "cool", "tcycle", "geocool"]) & p.d.isin([10, 20]) & (p.n == 2000)].assign(method=lambda x: x.method + "_1e8")
        lg = pd.concat([g[KEY + ["method", "mean", "hit", "sec"]].assign(method=lambda x: x.method + "_1e9"), e[KEY + ["method", "mean", "hit", "sec"]], s8[KEY + ["method", "mean", "hit", "sec"]]])
        lg.to_csv(A / "per_graph_long.csv", index=False, lineterminator="\n", float_format="%.6g")
        lr = pd.concat([compare(lg, "eo_1e8", sorted(lg.method.unique())), compare(lg, "none_1e9", sorted(lg.method.unique()))])
        lr.to_csv(A / "judge_long.csv", index=False, lineterminator="\n", float_format="%.6g")
        print(lg.groupby(["d", "method"])[["mean", "hit", "sec"]].mean().round(2).to_string()); print(lr.drop(columns=["n"]).round(3).to_string(index=False))
