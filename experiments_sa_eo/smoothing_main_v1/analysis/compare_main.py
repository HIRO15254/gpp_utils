"""平滑化 本実験 v1（N=2000, D=40, 10^8）の図と表。定温SA・平滑化A〜D・EO を比べる（徐冷は入れない）。

使い方: python compare_main.py <agg> <out>
  <agg>: ../agg（final.csv.gz, trace_mean.csv.gz, baseline_final.csv.gz, baseline_trace_mean.csv.gz）
出力: response_A〜D, process_best, anytime（.png/.pdf）, summary.csv, cv_table.md
A = softmin、B = twohop、C = refpull、D = stun。D の強さは s = g·Δ̄ で表示する（../agg/stage2_meta.json）。"""
import csv, gzip, json, math, statistics as st, sys
from collections import defaultdict
import gpp_style as gs
from matplotlib.lines import Line2D

AGG, OUT = sys.argv[1], sys.argv[2]
KINDS = ['random', 'geometric']; NBS = ['flip', 'swap']
KIND_JA = {'random': 'ランダムグラフ', 'geometric': '幾何的グラフ'}
FAM = {'softmin': 'A', 'twohop': 'B', 'refpull': 'C', 'stun': 'D'}
PSYM = {'softmin': 'β', 'twohop': 'λ', 'refpull': 'γ', 'stun': 's'}
FCOL = {'none': gs.BLACK, 'softmin': '#d0312d', 'twohop': '#118c8c', 'refpull': '#4a8f2c', 'stun': '#8a6a00'}
LEVEL_COLS = ['#8e1230', '#d9661a', '#8a6a00', '#118c8c', '#2f7fd0', '#283c9c']
DASH = (0, (4, 2))
THETA_STAR = {'random': 0.05, 'geometric': 1.10}
meta = json.load(open(f'{AGG}/stage2_meta.json', encoding='utf-8'))


def pv(p):
    return None if p == '' else (math.inf if p == 'inf' else float(p))


def s_of(kind, nb, g):
    m = meta[f'{kind}_{nb}']
    i = min(range(len(m['stun_g'])), key=lambda j: abs(m['stun_g'][j] - g))
    return m['stun_s'][i]


final = defaultdict(lambda: defaultdict(dict))   # (kind, nb, fam, p) -> Θ -> seed -> f(y(x*))
trace = defaultdict(dict)                          # (kind, nb, fam, p, Θ) -> step -> mean
for r in csv.DictReader(gzip.open(f'{AGG}/final.csv.gz', 'rt', encoding='utf-8')):
    fam, p = r['smoother'], pv(r['param'])
    if fam == 'none':
        continue  # 平滑化なしは既存結果を使う（ビット単位で一致を確認済み）
    if fam == 'stun':
        p = s_of(r['graph_kind'], r['neighborhood'], p)
    final[(r['graph_kind'], r['neighborhood'], fam, p)][round(float(r['theta']), 2)][int(r['seed'])] = float(r['basin_best'])
for r in csv.DictReader(gzip.open(f'{AGG}/trace_mean.csv.gz', 'rt', encoding='utf-8')):
    fam, p = r['smoother'], pv(r['param'])
    if fam == 'none':
        continue
    if fam == 'stun':
        p = s_of(r['graph_kind'], r['neighborhood'], p)
    trace[(r['graph_kind'], r['neighborhood'], fam, p, round(float(r['theta']), 2))][int(r['step'])] = float(r['basin_best_mean'])
for r in csv.DictReader(gzip.open(f'{AGG}/baseline_final.csv.gz', 'rt', encoding='utf-8')):
    fam = 'none' if r['method'] == 'sa' else 'eo'
    final[(r['graph_kind'], r['neighborhood'], fam, None)][round(float(r['param']), 2)][int(r['seed'])] = float(r['basin_best'])
for r in csv.DictReader(gzip.open(f'{AGG}/baseline_trace_mean.csv.gz', 'rt', encoding='utf-8')):
    fam = 'none' if r['method'] == 'sa' else 'eo'
    trace[(r['graph_kind'], r['neighborhood'], fam, None, round(float(r['param']), 2))][int(r['step'])] = float(r['basin_best_mean'])

levels = defaultdict(list)
for (_, _, fam, p) in final:
    if p not in levels[fam]:
        levels[fam].append(p)
for fam in levels:
    levels[fam].sort(key=lambda p: -1 if p is None else p)


def ms(xs):
    xs = list(xs); return st.mean(xs), st.stdev(xs) / math.sqrt(len(xs))


def resp(kind, nb, fam, p, lo=-9, hi=9):
    th = final[(kind, nb, fam, p)]
    return [(t,) + ms(th[t].values()) for t in sorted(th) if lo <= t <= hi]


def best(kind, nb, fam, p):
    return min(resp(kind, nb, fam, p), key=lambda r: (r[1], r[0]))


def best_level(kind, nb, fam):
    return min(((best(kind, nb, fam, p), p) for p in levels[fam]), key=lambda x: x[0][1])


def cv(th):
    out = []
    for tr, te in ((range(0, 16), range(16, 32)), (range(16, 32), range(0, 16))):
        bt = min(th, key=lambda t: sum(th[t][s] for s in tr))
        out += [th[bt][s] for s in te]
    return ms(out)


def name(fam, p=None):
    if fam == 'none':
        return '定温SA'
    if fam == 'eo':
        return 'EO'
    b = f'平滑化{FAM[fam]}'
    return b if p is None else f'{b} {PSYM[fam]}={"∞" if p == math.inf else f"{p:g}"}'


H_EO = Line2D([], [], color=gs.COLOR['eo'], ls=DASH, lw=1.2, label='EO（最適な τ）')


def panels():
    fig, axes = gs.grid(2, 2, panel=(3.6, 2.9))
    return fig, axes, [(axes[i][j], kind, nb) for i, kind in enumerate(KINDS) for j, nb in enumerate(NBS)]


def title(ax, kind, nb):
    gs.label_nd(ax, 2000, 40, f'{KIND_JA[kind]}・{nb.capitalize()}')


# ---- 温度に対する応答 ----
for fam, letter in FAM.items():
    fig, axes, cells = panels()
    for ax, kind, nb in cells:
        ts = THETA_STAR[kind]; lo, hi = round(ts - 0.62, 2), round(ts + 0.27, 2)
        ys = []
        r0 = resp(kind, nb, 'none', None, lo, hi)
        ax.plot([r[0] for r in r0], [r[1] for r in r0], color=gs.BLACK, lw=1.8, label=name('none'))
        ys += [r[1] for r in r0]
        for c, p in zip(LEVEL_COLS, levels[fam]):
            r = resp(kind, nb, fam, p)
            ax.plot([x[0] for x in r], [x[1] for x in r], color=c, lw=1.1, label=name(fam, p))
            ys += [x[1] for x in r]
        e = best(kind, nb, 'eo', None)
        ax.axhline(e[1], color=gs.COLOR['eo'], ls=DASH, lw=1.2)
        ys.append(e[1])
        y0, y1 = min(ys), sorted(ys)[int(0.55 * len(ys))]
        ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.08 * (y1 - y0))
        ax.set_xlim(lo, hi)
        title(ax, kind, nb)
    gs.grid_labels(axes, gs.PLAB['sa'], gs.YL['best'])
    h, _ = axes[0][0].get_legend_handles_labels()
    gs.grid_legend(fig, h + [H_EO], ncol=4, y=1.04)
    gs.save(fig, OUT, f'response_{letter}')

# ---- 最適なパラメータでの推移 ----
ORDER = ['none', 'softmin', 'twohop', 'refpull', 'stun']
chosen = {}
fig, axes, cells = panels()
for ax, kind, nb in cells:
    for fam in ORDER:
        (t, m, se), p = best_level(kind, nb, fam)
        chosen[(kind, nb, fam)] = (p, t, m, se)
        tr = sorted(trace[(kind, nb, fam, p, t)].items())
        ax.plot([s for s, _ in tr if s > 0], [v for s, v in tr if s > 0], color=FCOL[fam],
                lw=1.8 if fam == 'none' else 1.1, label=name(fam))
    (t, m, se) = best(kind, nb, 'eo', None)
    chosen[(kind, nb, 'eo')] = (None, t, m, se)
    et = sorted(trace[(kind, nb, 'eo', None, t)].items())
    ax.plot([s for s, _ in et if s > 0], [v for s, v in et if s > 0], color=gs.COLOR['eo'], ls=DASH, lw=1.3)
    gs.log_steps(ax, 1e3, 1e8)
    vals = [v for ln in ax.get_lines() for s, v in zip(ln.get_xdata(), ln.get_ydata()) if s >= 1e6]
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - 0.1 * (hi - lo), lo + 2.5 * (hi - lo))
    title(ax, kind, nb)
gs.grid_labels(axes, gs.XL_STEP, gs.YL['best'])
h, _ = axes[0][0].get_legend_handles_labels()
gs.grid_legend(fig, h + [H_EO], ncol=6, y=1.0)
gs.save(fig, OUT, 'process_best')

# ---- 打ち切りステップ数ごとにパラメータを選び直した値 ----
env = defaultdict(lambda: defaultdict(lambda: math.inf))   # (kind, nb, fam) -> step -> min
for (kind, nb, fam, p, t), tr in trace.items():
    if fam == 'none' and abs(t - THETA_STAR[kind]) > 0.25 + 1e-9:
        continue  # 平滑化A〜Cと同じ Θ*±0.25 の範囲から選ぶ
    for s, v in tr.items():
        env[(kind, nb, fam)][s] = min(env[(kind, nb, fam)][s], v)
fig, axes, cells = panels()
anyt = {}
for ax, kind, nb in cells:
    for fam in ORDER + ['eo']:
        e = env[(kind, nb, fam)]
        xs = [s for s in sorted(e) if s > 0]
        anyt[(kind, nb, fam)] = e
        if fam == 'eo':
            ax.plot(xs, [e[s] for s in xs], color=gs.COLOR['eo'], ls=DASH, lw=1.3)
        else:
            ax.plot(xs, [e[s] for s in xs], color=FCOL[fam], lw=1.8 if fam == 'none' else 1.1, label=name(fam))
    gs.log_steps(ax, 1e3, 1e8)
    vals = [v for ln in ax.get_lines() for s, v in zip(ln.get_xdata(), ln.get_ydata()) if s >= 1e5]
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    title(ax, kind, nb)
gs.grid_labels(axes, gs.XL_STEP, gs.YL['best'])
h, _ = axes[0][0].get_legend_handles_labels()
gs.grid_legend(fig, h + [H_EO], ncol=6, y=1.0)
gs.save(fig, OUT, 'anytime')

# ---- 表 ----
G = [(k, nb) for k in KINDS for nb in NBS]
with open(f'{OUT}/summary.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['graph', 'nb', 'method', 'param', 'best_theta_or_tau', 'mean', 'se', 'vs_none_pct', 'cv_vs_none_pct', 'cv_z'])
    for g in G:
        b0 = best(*g, 'none', None); c0 = cv(final[g + ('none', None)])
        for fam in ORDER + ['eo']:
            for p in levels[fam]:
                t, m, se = best(*g, fam, p); c = cv(final[g + (fam, p)])
                w.writerow([g[0], g[1], name(fam), '' if p is None else p, t, round(m, 2), round(se, 2),
                            round(100 * (m - b0[1]) / b0[1], 3), round(100 * (c[0] - c0[0]) / c0[0], 3),
                            round((c[0] - c0[0]) / math.hypot(c[1], c0[1]), 2)])
with open(f'{OUT}/cv_table.md', 'w', encoding='utf-8') as f:
    f.write('| 設定 | ' + ' | '.join(f'{KIND_JA[k][:-3] if k=="random" else "幾何的"} {nb.capitalize()}' for k, nb in G) + ' |\n')
    f.write('|---' * (len(G) + 1) + '|\n')
    base = {g: cv(final[g + ('none', None)]) for g in G}
    f.write('| 定温SA（交差検証値） | ' + ' | '.join(f'{base[g][0]:.1f} ± {base[g][1]:.1f}' for g in G) + ' |\n')
    for fam in ORDER[1:] + ['eo']:
        for p in levels[fam]:
            cells_ = []
            for g in G:
                m, se = cv(final[g + (fam, p)]); b, bse = base[g]
                z = (m - b) / math.hypot(se, bse)
                c = f'{100 * (m - b) / b:+.2f}% ({z:+.1f})'
                cells_.append(f'**{c}**' if abs(z) >= 2 else c)
            f.write(f'| {name(fam, p)} | ' + ' | '.join(cells_) + ' |\n')
for g in G:
    print(g, ' '.join(f'{name(fam)}[{chosen[g + (fam,)][0]}@{chosen[g + (fam,)][1]:+.2f}]={chosen[g + (fam,)][2]:.1f}' for fam in ORDER + ['eo']))
    print('   anytime', ' '.join(f'n=1e{e}:' + ','.join(f'{name(fam)[-1]}{anyt[g + (fam,)][10**e]:.0f}' for fam in ORDER + ['eo']) for e in (4, 5, 6, 7, 8)))
