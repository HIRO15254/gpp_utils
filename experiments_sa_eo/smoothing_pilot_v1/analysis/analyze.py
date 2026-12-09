"""平滑化パイロット（定温SA・Flip）と EO ベースラインの比較図・表を作る。

使い方: python analyze.py <agg ディレクトリ（final.csv, trace_mean.csv）> <eo_base.json> <出力ディレクトリ>
"""
import csv
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

import gpp_style as gs
from matplotlib.lines import Line2D

AGG, EOJ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
KINDS = ['random', 'geometric']
KIND_JA = {'random': 'ランダムグラフ', 'geometric': '幾何的グラフ'}
DS = [5, 10, 20]
N = 500
FAMILIES = ['softmin', 'twohop', 'refpull', 'stun']
FCOLOR = {'none': gs.BLACK, 'softmin': '#d0312d', 'twohop': '#118c8c', 'refpull': '#4a8f2c', 'stun': '#8a6a00'}
PNAME = {'softmin': 'β', 'twohop': 'λ', 'refpull': 'γ', 'stun': 'g'}
FNAME = {'none': '平滑化なし', 'softmin': 'softmin', 'twohop': 'twohop', 'refpull': 'refpull', 'stun': 'stun'}


def pval(fam, p):
    if fam == 'none':
        return None
    return math.inf if p == 'inf' else float(p)


def plabel(fam, p):
    if fam == 'none':
        return '平滑化なし'
    return f'{fam} {PNAME[fam]}={"∞" if p == math.inf else f"{p:g}"}'


# ---- SA ----------------------------------------------------------------------
final = defaultdict(list)  # (kind, d, fam, p, theta) -> [basin_best]
with open(os.path.join(AGG, 'final.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r['neighborhood'] != 'flip' or r['solver'] != 'sa':
            continue
        k = (r['graph_kind'], int(float(r['d'])), r['smoother'], pval(r['smoother'], r['param']), float(r['theta']))
        final[k].append(float(r['basin_best']))
settings = sorted({(k[2], k[3]) for k in final}, key=lambda s: (['none'] + FAMILIES).index(s[0]) * 100 + (0 if s[1] is None else (1e9 if s[1] == math.inf else s[1])))
thetas = sorted({k[4] for k in final})


def resp(kind, d, fam, p):
    rows = []
    for t in thetas:
        v = final.get((kind, d, fam, p, t))
        if v:
            rows.append((t, st.mean(v), st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0, len(v)))
    return rows


def best_of(rows):
    return min(rows, key=lambda x: (x[1], x[0]))


best = {}  # (kind, d, fam, p) -> (theta, mean, se, n)
for kind in KINDS:
    for d in DS:
        for fam, p in settings:
            rows = resp(kind, d, fam, p)
            if rows:
                best[(kind, d, fam, p)] = best_of(rows)

trace = defaultdict(dict)  # (kind, d, fam, p, theta) -> {step: mean}
with open(os.path.join(AGG, 'trace_mean.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r['neighborhood'] != 'flip' or r['solver'] != 'sa':
            continue
        k = (r['graph_kind'], int(float(r['d'])), r['smoother'], pval(r['smoother'], r['param']), float(r['theta']))
        trace[k][int(r['step'])] = float(r['basin_best_mean'])

# ---- EO ----------------------------------------------------------------------
eo = json.load(open(EOJ, encoding='utf-8'))
eo_best = {}
for key, (tau, m, se) in eo['best'].items():
    kind, d, nb = key.split('|')
    eo_best[(kind, int(d), nb)] = (tau, m, se)
eo_trace = {}
for key, tr in eo['trace'].items():
    kind, d, nb, tau = key.split('|')
    eo_trace[(kind, int(d), nb)] = sorted((int(s), v) for s, v in tr.items())

# ---- 表 ----------------------------------------------------------------------
with open(os.path.join(OUT, 'summary.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['graph', 'D', 'method', 'param', 'best_theta_or_tau', 'mean_f_y_xstar', 'se', 'runs', 'vs_none_pct', 'z_vs_none'])
    for kind in KINDS:
        for d in DS:
            b0 = best.get((kind, d, 'none', None))
            for fam, p in settings:
                b = best.get((kind, d, fam, p))
                if not b:
                    continue
                rel = 100 * (b[1] - b0[1]) / b0[1] if b0 else ''
                z = (b[1] - b0[1]) / math.hypot(b[2], b0[2]) if b0 and (b[2] or b0[2]) else ''
                w.writerow([kind, d, f'SA {fam}', '' if p is None else p, b[0], round(b[1], 3), round(b[2], 3), b[3],
                            rel if rel == '' else round(rel, 2), z if z == '' else round(z, 2)])
            for nb in ['flip', 'swap']:
                e = eo_best.get((kind, d, nb))
                if e and b0:
                    w.writerow([kind, d, f'EO {nb}', '', e[0], round(e[1], 3), round(e[2], 3), 32,
                                round(100 * (e[1] - b0[1]) / b0[1], 2), round((e[1] - b0[1]) / math.hypot(e[2], b0[2]), 2)])

# ---- 図1: ファミリーごとのパラメータ応答（Θ に対する最終値） ----------------------------------
for fam in FAMILIES:
    ps = [p for f2, p in settings if f2 == fam]
    if not ps:
        continue
    cols = gs.WARM[:2] + gs.COOL[:2] + [gs.WARM[2]]
    fig, axes = gs.grid(2, 3)
    for i, kind in enumerate(KINDS):
        for j, d in enumerate(DS):
            ax = axes[i][j]
            r0 = resp(kind, d, 'none', None)
            ax.plot([x[0] for x in r0], [x[1] for x in r0], color=gs.BLACK, lw=1.8, label='平滑化なし')
            for c, p in zip(cols, ps):
                r = resp(kind, d, fam, p)
                ax.plot([x[0] for x in r], [x[1] for x in r], color=c, lw=1.1, label=plabel(fam, p))
            e = eo_best.get((kind, d, 'flip'))
            if e:
                ax.axhline(e[1], color=gs.COLOR['eo'], ls=(0, (4, 2)), lw=1.1, label='EO Flip（最適 τ）')
            ys = [x[1] for x in r0] + [x[1] for p in ps for x in resp(kind, d, fam, p)] + ([e[1]] if e else [])
            lo, hi = min(ys), sorted(ys)[int(0.6 * len(ys))]
            ax.set_ylim(lo - 0.08 * (hi - lo) - 1e-9, hi + 0.08 * (hi - lo))
            gs.label_nd(ax, N, d, KIND_JA[kind])
    gs.grid_labels(axes, gs.PLAB['sa'], gs.YL['best'])
    h, l = axes[0][0].get_legend_handles_labels()
    gs.grid_legend(fig, h, ncol=4, y=1.0)
    gs.save(fig, OUT, f'response_{fam}')

def set_level_axis(ax, ps, finite):
    ax.set_xscale('log')
    ticks = finite + ([max(finite) * 4] if math.inf in ps else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in finite] + (['∞'] if math.inf in ps else []))
    ax.xaxis.set_minor_formatter(gs.NullFormatter())
    ax.minorticks_off()


# ---- 図2: 平滑化の強さに対する、最適温度での最終値の改善率 ----------------------------------------
fig, axes = gs.grid(2, 4, panel=(2.6, 2.5))
dcol = {5: gs.WARM[1], 10: gs.COOL[1], 20: gs.COOL[3]}
for i, kind in enumerate(KINDS):
    for j, fam in enumerate(FAMILIES):
        ax = axes[i][j]
        ps = [p for f2, p in settings if f2 == fam]
        finite = [p for p in ps if p != math.inf]
        for d in DS:
            b0 = best[(kind, d, 'none', None)]
            xs, ys, es = [], [], []
            for p in ps:
                b = best.get((kind, d, fam, p))
                if not b:
                    continue
                x = p if p != math.inf else (max(finite) * 4 if finite else 1)
                xs.append(x); ys.append(100 * (b[1] - b0[1]) / b0[1]); es.append(100 * math.hypot(b[2], b0[2]) / b0[1])
            ax.errorbar(xs, ys, yerr=es, color=dcol[d], marker='o', ms=3, lw=1.1, capsize=2, label=f'D = {d}')
            e = eo_best.get((kind, d, 'flip'))
            if e:
                ax.axhline(100 * (e[1] - b0[1]) / b0[1], color=dcol[d], ls=(0, (4, 2)), lw=0.9)
        ax.axhline(0, color='#999', lw=0.8)
        set_level_axis(ax, ps, finite)
        ax.set_title(f'{KIND_JA[kind]}  {fam}', loc='left')
        ax.set_xlabel(PNAME[fam])
    axes[i][0].set_ylabel('平滑化なしからの差 [%]')
hs = [Line2D([], [], color=dcol[d], marker='o', ms=3, label=f'D = {d}（SA 平滑化）') for d in DS]
hs += [Line2D([], [], color='#555', ls=(0, (4, 2)), label='EO Flip（同じ色の D）')]
gs.grid_legend(fig, hs, ncol=4, y=1.0)
gs.save(fig, OUT, 'improve_vs_level')

# ---- 図3: 最適温度のずれ ---------------------------------------------------------------------
fig, axes = gs.grid(2, 4, panel=(2.6, 2.5))
for i, kind in enumerate(KINDS):
    for j, fam in enumerate(FAMILIES):
        ax = axes[i][j]
        ps = [p for f2, p in settings if f2 == fam]
        finite = [p for p in ps if p != math.inf]
        for d in DS:
            t0 = best[(kind, d, 'none', None)][0]
            xs = [p if p != math.inf else max(finite) * 4 for p in ps if (kind, d, fam, p) in best]
            ys = [best[(kind, d, fam, p)][0] - t0 for p in ps if (kind, d, fam, p) in best]
            ax.plot(xs, ys, color=dcol[d], marker='o', ms=3, lw=1.1, label=f'D = {d}')
        ax.axhline(0, color='#999', lw=0.8)
        set_level_axis(ax, ps, finite)
        ax.set_title(f'{KIND_JA[kind]}  {fam}', loc='left')
        ax.set_xlabel(PNAME[fam])
    axes[i][0].set_ylabel('最適 Θ − 平滑化なしの最適 Θ')
gs.grid_legend(fig, [Line2D([], [], color=dcol[d], marker='o', ms=3, label=f'D = {d}') for d in DS], ncol=3, y=1.0)
gs.save(fig, OUT, 'theta_shift')

# ---- 図4: 最適パラメータでの探索過程（各ファミリーの最良設定 + EO） ------------------------------------
fig, axes = gs.grid(2, 3)
for i, kind in enumerate(KINDS):
    for j, d in enumerate(DS):
        ax = axes[i][j]
        for fam in ['none'] + FAMILIES:
            cands = [(best[(kind, d, f2, p)], p) for f2, p in settings if f2 == fam and (kind, d, f2, p) in best]
            if not cands:
                continue
            (t, m, se, n), p = min(cands, key=lambda x: x[0][1])
            tr = sorted(trace[(kind, d, fam, p, t)].items())
            ax.plot([s for s, _ in tr if s > 0], [v for s, v in tr if s > 0], color=FCOLOR[fam],
                    lw=1.8 if fam == 'none' else 1.1,
                    label=FNAME[fam] if fam == 'none' else fam)
        et = eo_trace.get((kind, d, 'flip'))
        if et:
            ax.plot([s for s, _ in et if s > 0], [v for s, v in et if s > 0], color=gs.COLOR['eo'], ls=(0, (4, 2)), lw=1.3, label='EO Flip')
        gs.log_steps(ax, 1, 1e6)
        vals = [v for line in ax.get_lines() for s, v in zip(line.get_xdata(), line.get_ydata()) if s >= 1e4]
        if vals:
            lo, hi = min(vals), max(vals)
            ax.set_ylim(lo - 0.1 * (hi - lo) - 1e-9, lo + 3.0 * (hi - lo) + 1e-9)
        gs.label_nd(ax, N, d, KIND_JA[kind])
gs.grid_labels(axes, gs.XL_STEP, gs.YL['best'])
h, l = axes[0][0].get_legend_handles_labels()
gs.grid_legend(fig, h, ncol=6, y=0.99)
gs.save(fig, OUT, 'process_best')
print('ok', len(final), 'cells;', len(settings), 'settings;', len(thetas), 'thetas')
