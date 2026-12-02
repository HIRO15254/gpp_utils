"""確認実験（幾何的グラフ、128 シード）の集計と図。使い方: python3 confirm.py <results.jsonl> <out>"""
import json, sys, math, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import gpp_style as gs

src, OUT = sys.argv[1], sys.argv[2]
v = defaultdict(lambda: defaultdict(dict))  # (d, label) -> theta -> seed -> basin_best
for line in open(src):
    r = json.loads(line)
    sm = r['smoother']; kind = sm['kind']
    par = {k: x for k, x in sm.items() if k != 'kind'}
    lab = 'none' if kind == 'none' else f"{kind} {list(par.keys())[0] if False else ''}{list(par.values())[0]}"
    v[(int(r['graph']['d']), lab)][round(r['theta'], 2)][r['seed']] = r['basin_best'][-1]

def mean_se(xs):
    return st.mean(xs), st.stdev(xs) / math.sqrt(len(xs))

def cv(th):
    seeds = sorted(next(iter(th.values())))
    A, B = seeds[::2], seeds[1::2]
    out = []
    for tr, te in ((A, B), (B, A)):
        bt = min(th, key=lambda t: sum(th[t][s] for s in tr))
        out += [th[bt][s] for s in te]
    return mean_se(out)

labels = ['none', 'stun 0.001', 'stun 0.002', 'stun 0.003', 'stun 0.005', 'softmin 4.0']
rows = []
for d in (5, 10, 20):
    base = v[(d, 'none')]
    bt0 = min(base, key=lambda t: st.mean(base[t].values()))
    m0, s0 = cv(base)
    for lab in labels:
        th = v[(d, lab)]
        if not th:
            continue
        bt = min(th, key=lambda t: st.mean(th[t].values()))
        mb, sb = mean_se(list(th[bt].values()))
        mc, sc = cv(th)
        z = (mc - m0) / math.hypot(sc, s0)
        # 平滑化なしの最適 Θ での対応比較（同じシード）
        diffs = [th[bt0][s] - base[bt0][s] for s in base[bt0]]
        md, sd = mean_se(diffs)
        rows.append((d, lab, bt, mb, sb, mc, sc, 100 * (mc - m0) / m0, z, md, md / sd if sd > 0 else 0.0))
        print(f'D={d:2d} {lab:12s} bestΘ={bt:+.1f} best={mb:7.2f}({sb:4.2f}) CV={mc:7.2f}({sc:4.2f}) {100*(mc-m0)/m0:+6.1f}% z={z:+5.2f} | at none-bestΘ {bt0:+.1f}: diff={md:+6.2f} z={md/sd if sd>0 else 0:+5.2f}')
with open(f'{OUT}/confirm_summary.csv', 'w') as f:
    f.write('D,setting,best_theta,best_mean,best_se,cv_mean,cv_se,cv_vs_none_pct,cv_z,paired_diff_at_none_best_theta,paired_z\n')
    for r in rows:
        f.write(','.join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r) + '\n')

cols = {'none': (gs.BLACK, 1.8), 'stun 0.001': (gs.WARM[0], 1.1), 'stun 0.002': (gs.WARM[1], 1.1),
        'stun 0.003': (gs.WARM[2], 1.1), 'stun 0.005': (gs.WARM[3], 1.1), 'softmin 4.0': (gs.COOL[1], 1.1)}
names = {'none': '平滑化なし', 'softmin 4.0': 'softmin β=4'}
fig, axes = gs.grid(1, 3)
for j, d in enumerate((5, 10, 20)):
    ax = axes[0][j] if hasattr(axes[0], '__len__') else axes[j]
    for lab in labels:
        th = v[(d, lab)]
        ts = sorted(th)
        ms = [mean_se(list(th[t].values())) for t in ts]
        c, lw = cols[lab]
        ax.errorbar(ts, [m for m, _ in ms], yerr=[s for _, s in ms], color=c, lw=lw, capsize=1.5, elinewidth=0.6,
                    label=names.get(lab, lab.replace('stun ', 'stun g=')))
    gs.label_nd(ax, 500, d, '幾何的グラフ')
gs.grid_labels(axes, gs.PLAB['sa'], gs.YL['best'])
h, _ = (axes[0][0] if hasattr(axes[0], '__len__') else axes[0]).get_legend_handles_labels()
gs.grid_legend(fig, h, ncol=6, y=1.04)
gs.save(fig, OUT, 'confirm_geometric')
