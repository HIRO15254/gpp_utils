"""各ステップ数 n で打ち切ったときの「Θ（EO は τ）を最適に選んだ場合の f(y(x*)) 平均」を比べる図。
使い方: python3 anytime.py <agg dir> <export_eo dir> <out>"""
import csv, sys
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import gpp_style as gs

AGG, EXP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
KIND_JA = {'random': 'ランダムグラフ', 'geometric': '幾何的グラフ'}
DS = [5, 10, 20]

sa = defaultdict(lambda: defaultdict(lambda: float('inf')))
for r in csv.DictReader(open(f'{AGG}/trace_mean.csv')):
    key = (r['graph_kind'], int(float(r['d'])), r['smoother'], r['param'])
    s = int(float(r['step'])); v = float(r['basin_best_mean'])
    if v < sa[key][s]:
        sa[key][s] = v

cond = {}
for r in csv.DictReader(open(f'{EXP}/runs.tsv'), delimiter='\t'):
    if r['neighborhood'] == 'flip':
        cond[r['condition_id']] = (r['graph_kind'], int(float(r['expected_degree'])), r['tau'])
acc = defaultdict(lambda: [0.0, 0])
for r in csv.DictReader(open(f'{EXP}/traces.tsv'), delimiter='\t'):
    c = cond.get(r['condition_id'])
    if c is None or r['basin_real_from_best'] == '':
        continue
    a = acc[(c, int(r['step']))]; a[0] += float(r['basin_real_from_best']); a[1] += 1
eo = defaultdict(lambda: defaultdict(lambda: float('inf')))
for ((kind, d, tau), s), (tot, n) in acc.items():
    m = tot / n
    if m < eo[(kind, d)][s]:
        eo[(kind, d)][s] = m

series = [('none', '', gs.BLACK, 1.8, '平滑化なし'),
          ('twohop', '0.25', gs.COOL[2], 1.1, 'twohop λ=0.25'),
          ('twohop', '0.5', gs.COOL[0], 1.1, 'twohop λ=0.5'),
          ('twohop', '1.0', gs.COOL[1], 1.1, 'twohop λ=1')]
fig, axes = gs.grid(2, 3)
for i, kind in enumerate(['random', 'geometric']):
    for j, d in enumerate(DS):
        ax = axes[i][j]
        for sm, p, col, lw, lab in series:
            t = sa[(kind, d, sm, p)]
            xs = [s for s in sorted(t) if s > 0]
            ax.plot(xs, [t[s] for s in xs], color=col, lw=lw, label=lab)
        t = eo[(kind, d)]
        xs = [s for s in sorted(t) if s > 0]
        ax.plot(xs, [t[s] for s in xs], color=gs.COLOR['eo'], ls=(0, (4, 2)), lw=1.3, label='EO Flip')
        gs.log_steps(ax, 1, 1e6)
        gs.label_nd(ax, 500, d, KIND_JA[kind])
gs.grid_labels(axes, gs.XL_STEP, gs.YL['best'])
h, _ = axes[0][0].get_legend_handles_labels()
gs.grid_legend(fig, h, ncol=5, y=0.99)
gs.save(fig, OUT, 'anytime_twohop')
print('ok')
