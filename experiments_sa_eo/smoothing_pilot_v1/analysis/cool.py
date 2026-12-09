"""対照実験（全対一様平滑化 uniform と、その温度成分 cool = 徐冷）の集計と図。
使い方: python3 cool.py <out> <results.jsonl>...
確認実験3（細かい温度格子の none / stun）と sa_cool_d*.toml の結果を一緒に渡す。
出力: cool_summary.csv, cool_geometric.png/.pdf"""
import json, sys, math, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import gpp_style as gs

OUT, srcs = sys.argv[1], sys.argv[2:]
v = defaultdict(lambda: defaultdict(dict))  # (d, kind, param) -> theta -> seed -> f(y(x*))
for src in srcs:
    for line in open(src):
        r = json.loads(line)
        sm = r['smoother']
        par = next((x for k, x in sm.items() if k != 'kind'), None)
        v[(int(r['graph']['d']), sm['kind'], par)][round(r['theta'], 2)][r['seed']] = r['basin_best'][-1]

def mean_se(xs):
    return st.mean(xs), st.stdev(xs) / math.sqrt(len(xs))

def cv(th):
    """シードを偶奇に分け、片方で最適な Θ を選んで他方で評価した値。"""
    seeds = sorted(next(iter(th.values())))
    A, B = seeds[::2], seeds[1::2]
    out = []
    for tr, te in ((A, B), (B, A)):
        bt = min(th, key=lambda t: sum(th[t][s] for s in tr))
        out += [th[bt][s] for s in te]
    return mean_se(out)

ORDER = {'none': 0, 'stun': 1, 'cool': 2, 'uniform': 3}
NAMES = {'none': '平滑化なし', 'stun': 'stun g={}', 'cool': '徐冷 λ₀={}', 'uniform': '全対一様 λ₀={}'}
rows = []
for d in sorted({k[0] for k in v}):
    keys = sorted((k for k in v if k[0] == d), key=lambda k: (ORDER[k[1]], k[2] or 0))
    res = {}
    for k in keys:
        th = v[k]
        bt = min(th, key=lambda t: st.mean(th[t].values()))
        res[k] = (bt, mean_se(list(th[bt].values())), cv(th), len(th[bt]))
    m0, s0 = res[(d, 'none', None)][2]
    for k in keys:
        bt, (m, se), (mc, sc), n = res[k]
        z = (mc - m0) / math.hypot(sc, s0)
        rows.append((d, k[1], '' if k[2] is None else k[2], bt, m, se, mc, sc, 100 * (mc - m0) / m0, z, n))
        print(f'D={d:2d} {NAMES[k[1]].format(k[2]):16s} bestΘ={bt:+.2f} best={m:7.2f}({se:.2f}) '
              f'CV={mc:7.2f}({sc:.2f}) {100 * (mc - m0) / m0:+6.1f}% z={z:+.2f} n={n}')
with open(f'{OUT}/cool_summary.csv', 'w') as f:
    f.write('D,kind,param,best_theta,best_mean,best_se,cv_mean,cv_se,cv_vs_none_pct,cv_z,runs\n')
    for r in rows:
        f.write(','.join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r) + '\n')

STYLE = {'none': (gs.BLACK, 1.8, '-'), 'stun': (gs.WARM[1], 1.2, '-'), 'uniform': (gs.COOL[3], 1.2, (0, (4, 2)))}
fig, axes = gs.grid(1, 3)
for j, d in enumerate(sorted({k[0] for k in v})):
    ax = axes[0][j] if hasattr(axes[0], '__len__') else axes[j]
    cools = sorted(k[2] for k in v if k[0] == d and k[1] == 'cool')
    for k in sorted((k for k in v if k[0] == d), key=lambda k: (ORDER[k[1]], k[2] or 0)):
        th = v[k]
        ts = sorted(th)
        ms = [mean_se(list(th[t].values())) for t in ts]
        c, lw, ls = STYLE.get(k[1], (gs.COOL[cools.index(k[2])] if k[1] == 'cool' else gs.BLACK, 1.2, '-'))
        eb = ax.errorbar(ts, [m for m, _ in ms], yerr=[s for _, s in ms], color=c, lw=lw, capsize=1.5,
                         elinewidth=0.6, label=NAMES[k[1]].format(k[2]) if k[1] != 'stun' else 'stun（最良の g）')
        eb[0].set_linestyle(ls)
    gs.label_nd(ax, 500, d, '幾何的グラフ')
gs.grid_labels(axes, gs.PLAB['sa'], gs.YL['best'])
h, _ = (axes[0][0] if hasattr(axes[0], '__len__') else axes[0]).get_legend_handles_labels()
gs.grid_legend(fig, h, ncol=6, y=1.04)
gs.save(fig, OUT, 'cool_geometric')
