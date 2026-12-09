"""定温SA・平滑化A〜D・EO を、パラメータ応答とステップ数の2つの見方で比べる図と表を作る。

使い方:
    python3 compare.py <本計算の agg> <eo_base.json> <EO の export> <out> [--cool <徐冷の agg> [<n>=<徐冷の agg> ...]]

- 本計算の agg: ../sa_flip_n500.toml の結果を ../aggregate.py にかけたもの（final.csv, trace_mean.csv）
- --cool を付けると、徐冷も比較に加える（付けなければ徐冷は図にも表にも出ない）
  - 徐冷の agg: ../sa_cool_n500.toml の結果を同じく集計したもの
  - <n>=<agg>: ../sa_cool_n500.toml の max_steps を n に書き換えて計算した徐冷（打ち切り n に合わせたスケジュール）
出力: response_A〜D, process_best, anytime（.png / .pdf）、compare_summary.csv。
      --cool のときは response_cool と cv_cool.md も出力する。
A = softmin、B = twohop、C = refpull、D = stun、徐冷 = cool。"""
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict

import gpp_style as gs
from matplotlib.lines import Line2D

ARGS = sys.argv[1:]
COOL, BUDGET = None, {}
if '--cool' in ARGS:
    i = ARGS.index('--cool')
    COOL = ARGS[i + 1]
    BUDGET = dict((int(a.split('=')[0]), a.split('=')[1]) for a in ARGS[i + 2:])
    ARGS = ARGS[:i]
AGG, EOJ, EXP, OUT = ARGS
KINDS = ['random', 'geometric']
KIND_JA = {'random': 'ランダムグラフ', 'geometric': '幾何的グラフ'}
DS = [5, 10, 20]
N = 500
FAM = {'softmin': 'A', 'twohop': 'B', 'refpull': 'C', 'stun': 'D'}
PSYM = {'softmin': 'β', 'twohop': 'λ', 'refpull': 'γ', 'stun': 'g', 'cool': 'λ₀'}
FCOL = {'none': gs.BLACK, 'cool': '#d9661a', 'softmin': '#d0312d', 'twohop': '#118c8c', 'refpull': '#4a8f2c', 'stun': '#8a6a00'}
LEVEL_COLS = gs.WARM[:2] + gs.COOL[:3]
DASH = (0, (4, 2))
COOL_REP = 0.8          # 平滑化の図に重ねる徐冷の強さ


def pval(p):
    return None if p == '' else (math.inf if p == 'inf' else float(p))


def name(fam, p=None):
    if fam == 'none':
        return '定温SA'
    base = '徐冷' if fam == 'cool' else f'平滑化{FAM[fam]}'
    return base if p is None else f'{base} {PSYM[fam]}={"∞" if p == math.inf else f"{p:g}"}'


def load(agg):
    final = defaultdict(dict)   # (kind, d, fam, p) -> theta -> seed -> f(y(x*))
    for r in csv.DictReader(open(f'{agg}/final.csv', encoding='utf-8')):
        k = (r['graph_kind'], int(float(r['d'])), r['smoother'], pval(r['param']))
        final[k].setdefault(float(r['theta']), {})[int(r['seed'])] = float(r['basin_best'])
    trace = defaultdict(dict)   # (kind, d, fam, p, theta) -> step -> mean
    for r in csv.DictReader(open(f'{agg}/trace_mean.csv', encoding='utf-8')):
        k = (r['graph_kind'], int(float(r['d'])), r['smoother'], pval(r['param']), float(r['theta']))
        trace[k][int(r['step'])] = float(r['basin_best_mean'])
    return final, trace


final, trace = load(AGG)
if COOL:
    cf, ct = load(COOL)
    final.update(cf); trace.update(ct)
levels = defaultdict(list)
for (_, _, fam, p) in final:
    if p not in levels[fam]:
        levels[fam].append(p)
for fam in levels:
    levels[fam].sort(key=lambda p: -1 if p is None else p)


def mean_se(xs):
    xs = list(xs)
    return st.mean(xs), st.stdev(xs) / math.sqrt(len(xs))


def resp(kind, d, fam, p):
    th = final[(kind, d, fam, p)]
    return [(t,) + mean_se(th[t].values()) for t in sorted(th)]


def best(kind, d, fam, p):
    return min(resp(kind, d, fam, p), key=lambda r: (r[1], r[0]))


def best_level(kind, d, fam):
    return min(((best(kind, d, fam, p), p) for p in levels[fam]), key=lambda x: x[0][1])


def cv(th):
    """32実行を前半16・後半16に分け、片方で最適な Θ を選んで他方で評価した値。"""
    out = []
    for tr, te in ((range(0, 16), range(16, 32)), (range(16, 32), range(0, 16))):
        bt = min(th, key=lambda t: sum(th[t][s] for s in tr))
        out += [th[bt][s] for s in te]
    return mean_se(out)


eo = json.load(open(EOJ, encoding='utf-8'))
eo_best = {(k.split('|')[0], int(k.split('|')[1])): v for k, v in eo['best'].items() if k.endswith('|flip')}
eo_trace = {(k.split('|')[0], int(k.split('|')[1])): sorted((int(s), v) for s, v in tr.items())
            for k, tr in eo['trace'].items() if k.split('|')[2] == 'flip'}
H_EO = Line2D([], [], color=gs.COLOR['eo'], ls=DASH, lw=1.2, label='EO（最適な τ）')


def panels():
    fig, axes = gs.grid(2, 3)
    return fig, axes, [(axes[i][j], kind, d) for i, kind in enumerate(KINDS) for j, d in enumerate(DS)]


def response_fig(fam, out_name):
    fig, axes, cells = panels()
    for ax, kind, d in cells:
        ys = []
        r0 = resp(kind, d, 'none', None)
        ax.plot([r[0] for r in r0], [r[1] for r in r0], color=gs.BLACK, lw=1.8, label=name('none'))
        ys += [r[1] for r in r0]
        if COOL and fam != 'cool':
            r = resp(kind, d, 'cool', COOL_REP)
            ax.plot([x[0] for x in r], [x[1] for x in r], color=FCOL['cool'], lw=1.5, label=name('cool', COOL_REP))
            ys += [x[1] for x in r]
        for c, p in zip(LEVEL_COLS, levels[fam]):
            r = resp(kind, d, fam, p)
            ax.plot([x[0] for x in r], [x[1] for x in r], color=c, lw=1.1, label=name(fam, p))
            ys += [x[1] for x in r]
        e = eo_best[(kind, d)]
        ax.axhline(e[1], color=gs.COLOR['eo'], ls=DASH, lw=1.2)
        ys.append(e[1])
        lo, hi = min(ys), sorted(ys)[int(0.6 * len(ys))]
        ax.set_ylim(lo - 0.08 * (hi - lo) - 1e-9, hi + 0.08 * (hi - lo))
        gs.label_nd(ax, N, d, KIND_JA[kind])
    gs.grid_labels(axes, gs.PLAB['sa'], gs.YL['best'])
    h, _ = axes[0][0].get_legend_handles_labels()
    gs.grid_legend(fig, h + [H_EO], ncol=4, y=1.0)
    gs.save(fig, OUT, out_name)


if COOL:
    response_fig('cool', 'response_cool')
for fam, letter in FAM.items():
    response_fig(fam, f'response_{letter}')

# ---- 最適なパラメータでの推移 ---------------------------------------------------------------------------
ORDER = ['none'] + (['cool'] if COOL else []) + ['softmin', 'twohop', 'refpull', 'stun']
fig, axes, cells = panels()
chosen = {}
for ax, kind, d in cells:
    for fam in ORDER:
        (t, m, se), p = best_level(kind, d, fam)
        chosen[(kind, d, fam)] = (p, t, m, se)
        tr = sorted(trace[(kind, d, fam, p, t)].items())
        ax.plot([s for s, _ in tr if s > 0], [v for s, v in tr if s > 0], color=FCOL[fam],
                lw=1.8 if fam == 'none' else 1.2, label=name(fam))
    et = eo_trace[(kind, d)]
    ax.plot([s for s, _ in et if s > 0], [v for s, v in et if s > 0], color=gs.COLOR['eo'], ls=DASH, lw=1.3)
    gs.log_steps(ax, 1, 1e6)
    vals = [v for ln in ax.get_lines() for s, v in zip(ln.get_xdata(), ln.get_ydata()) if s >= 1e4]
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - 0.08 * (hi - lo) - 1e-9, lo + 1.6 * (hi - lo) + 1e-9)
    ax.set_xlim(1e2, 1e6); ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    gs.label_nd(ax, N, d, KIND_JA[kind])
gs.grid_labels(axes, gs.XL_STEP, gs.YL['best'])
h, _ = axes[0][0].get_legend_handles_labels()
gs.grid_legend(fig, h + [H_EO], ncol=7, y=0.99)
gs.save(fig, OUT, 'process_best')

# ---- 打ち切りステップ数ごとに最適なパラメータを選んだ値 -------------------------------------------------------
env = defaultdict(lambda: defaultdict(lambda: math.inf))   # (kind, d, fam, p) -> step -> Θ について最小の平均
for (kind, d, fam, p, t), tr in trace.items():
    for s, v in tr.items():
        env[(kind, d, fam, p)][s] = min(env[(kind, d, fam, p)][s], v)
cond = {}
for r in csv.DictReader(open(f'{EXP}/runs.tsv', encoding='utf-8'), delimiter='\t'):
    if r['neighborhood'] == 'flip':
        cond[r['condition_id']] = (r['graph_kind'], int(float(r['expected_degree'])), r['tau'])
acc = defaultdict(lambda: [0.0, 0])
for r in csv.DictReader(open(f'{EXP}/traces.tsv', encoding='utf-8'), delimiter='\t'):
    c = cond.get(r['condition_id'])
    if c is not None and r['basin_real_from_best'] != '':
        a = acc[(c, int(r['step']))]; a[0] += float(r['basin_real_from_best']); a[1] += 1
eo_env = defaultdict(lambda: defaultdict(lambda: math.inf))
for ((kind, d, tau), s), (tot, n) in acc.items():
    eo_env[(kind, d)][s] = min(eo_env[(kind, d)][s], tot / n)
budget = defaultdict(dict)   # (kind, d) -> n -> (λ0 と Θ について最小の最終平均, λ0, Θ)
for n, agg in sorted(BUDGET.items()):
    bf, _ = load(agg)
    for (kind, d, fam, p), th in bf.items():
        m, t = min((st.mean(v.values()), t) for t, v in th.items())
        if n not in budget[(kind, d)] or m < budget[(kind, d)][n][0]:
            budget[(kind, d)][n] = (m, p, t)
if COOL:
    for kind in KINDS:
        for d in DS:
            (t, m, se), p = best_level(kind, d, 'cool')
            budget[(kind, d)][1000000] = (m, p, t)
SER = [('none', None, gs.BLACK, 1.8), ('twohop', 0.25, gs.COOL[2], 1.1), ('twohop', 0.5, gs.COOL[0], 1.1), ('twohop', 1.0, gs.COOL[1], 1.1)]
fig, axes, cells = panels()
for ax, kind, d in cells:
    for fam, p, col, lw in SER:
        e = env[(kind, d, fam, p)]
        xs = [s for s in sorted(e) if s > 0]
        ax.plot(xs, [e[s] for s in xs], color=col, lw=lw, label=name(fam, p))
    if COOL:
        b = budget[(kind, d)]
        ax.plot(sorted(b), [b[n][0] for n in sorted(b)], color=FCOL['cool'], lw=1.2, marker='o', ms=3.5,
                label='徐冷（n で終わる予定、最適な λ₀）')
    e = eo_env[(kind, d)]
    xs = [s for s in sorted(e) if s > 0]
    ax.plot(xs, [e[s] for s in xs], color=gs.COLOR['eo'], ls=DASH, lw=1.3)
    gs.log_steps(ax, 1, 1e6)
    ax.set_xlim(1e2, 1e6); ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    vals = [v for ln in ax.get_lines() for s, v in zip(ln.get_xdata(), ln.get_ydata()) if s >= 1e3]
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - 0.06 * (hi - lo) - 1e-9, hi + 0.06 * (hi - lo))
    gs.label_nd(ax, N, d, KIND_JA[kind])
gs.grid_labels(axes, gs.XL_STEP, gs.YL['best'])
h, _ = axes[0][0].get_legend_handles_labels()
gs.grid_legend(fig, h + [H_EO], ncol=3 if COOL else 5, y=1.02 if COOL else 0.99)
gs.save(fig, OUT, 'anytime')

# ---- 表 ------------------------------------------------------------------------------------------
G = [(k, d) for k in KINDS for d in DS]
with open(f'{OUT}/compare_summary.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['graph', 'D', 'method', 'param', 'best_theta_or_tau', 'mean_f_y_xstar', 'se', 'vs_none_pct', 'z_vs_none'])
    for kind, d in G:
        b0 = best(kind, d, 'none', None)
        for fam in ORDER:
            for p in levels[fam]:
                t, m, se = best(kind, d, fam, p)
                w.writerow([kind, d, name(fam), '' if p is None else p, t, round(m, 3), round(se, 3),
                            round(100 * (m - b0[1]) / b0[1], 2), round((m - b0[1]) / math.hypot(se, b0[2]), 2) if fam != 'none' else ''])
        t, m, se = eo_best[(kind, d)]
        w.writerow([kind, d, 'EO', '', t, round(m, 3), round(se, 3), round(100 * (m - b0[1]) / b0[1], 2),
                    round((m - b0[1]) / math.hypot(se, b0[2]), 2)])
    for (kind, d), b in sorted(budget.items()):
        for n in sorted(b):
            w.writerow([kind, d, f'徐冷 n={n}', b[n][1], b[n][2], round(b[n][0], 3), '', '', ''])
if COOL:
    base = {g: cv(final[g + ('none', None)]) for g in G}
    with open(f'{OUT}/cv_cool.md', 'w', encoding='utf-8') as f:
        for p in levels['cool']:
            cellsv = []
            for g in G:
                m, se = cv(final[g + ('cool', p)]); b, bse = base[g]
                z = (m - b) / math.hypot(se, bse)
                c = f'{100 * (m - b) / b:+.1f}% ({z:+.1f})'
                cellsv.append(f'**{c}**' if abs(z) >= 2 else c)
            f.write(f'| 徐冷 λ₀={p:g} | ' + ' | '.join(cellsv) + ' |\n')
for kind, d in G:
    print(kind, d, ' '.join(f'{name(fam)}[{chosen[(kind, d, fam)][0]}@{chosen[(kind, d, fam)][1]:+.1f}]={chosen[(kind, d, fam)][2]:.2f}' for fam in ORDER),
          'EO=%.2f' % eo_best[(kind, d)][1])
    if COOL:
        print('   budget', ' '.join(f'{n}:{v[0]:.1f}(λ0={v[1]},Θ={v[2]:+.1f})' for n, v in sorted(budget[(kind, d)].items())))
