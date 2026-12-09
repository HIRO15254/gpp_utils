"""平滑化A〜Dと徐冷の図解（模式図）を作る。実験データは使わない。
使い方: python3 illustrate.py <out>
出力: illust_A, illust_B, illust_C, illust_D, illust_cool（それぞれ .png / .pdf）
A = softmin、B = twohop、C = refpull、D = stun（SPEC.md 4.1〜4.4）、徐冷 = cool（4.6）。"""
import math
import sys

import numpy as np
import gpp_style as gs
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

OUT = sys.argv[1]
C = {'A': '#d0312d', 'B': '#118c8c', 'C': '#4a8f2c', 'D': '#8a6a00', 'cool': '#d9661a'}
GREY = '#9a9a9a'
PANEL = (3.45, 2.7)


def pair():
    fig, axes = gs.grid(1, 2, panel=PANEL, gridspec_kw={'wspace': 0.28})
    return fig, axes[0][0], axes[0][1]


def bare(ax, xlabel, ylabel):
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(False)


def note(ax, text, xy, xytext, color=gs.BLACK, ha='center'):
    ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va='center', fontsize=8, color=color,
                arrowprops=dict(arrowstyle='-', color=color, lw=0.7, shrinkA=1, shrinkB=2))


def softmin(vals, beta):
    v = np.asarray(vals, float)
    if beta == 0:
        return v.mean()
    if math.isinf(beta):
        return v.min()
    m = v.min()
    return m - math.log(np.mean(np.exp(-beta * (v - m)))) / beta


# ---- 平滑化A: 半径1の近傍での soft-min -------------------------------------------------------------
fig, a, b = pair()
ball = [10, 12, 11, 13, 9, 12, 14, 11, 7]          # f(x) と 8 個の近傍の値（例）
a.bar([0], ball[:1], color=gs.BLACK, width=0.7)
a.bar(range(1, len(ball)), ball[1:], color='#c9c9c9', width=0.7)
for beta, lab, ls in ((0, 'β → 0（近傍の平均）', (0, (1, 1.5))), (1, 'β = 1', (0, (4, 2))), (math.inf, 'β = ∞（近傍の最小）', '-')):
    y = softmin(ball, beta)
    a.plot([-0.6, len(ball) - 0.4], [y, y], color=C['A'], lw=1.3, ls=ls, label=lab)
a.set_xticks([0, 4.5]); a.set_xticklabels(['x', 'x の近傍（1頂点を反転した解）'])
a.tick_params(axis='x', length=0)
a.set_ylim(0, 19.5); a.set_xlim(-0.8, len(ball) - 0.2); a.set_yticks([0, 5, 10, 15])
a.set_ylabel('f'); a.grid(axis='x', visible=False)
a.legend(loc='upper center', ncol=1, title='Φ(x)', title_fontsize=8, handlelength=2.2, borderaxespad=0.1)
a.set_title('(a) 近傍の値を1つにまとめる', loc='left')

f = np.array([10, 9, 10, 8, 9, 7, 8, 6, 7, 5, 6, 5, 6, 7, 8.5, 9.5, 10, 10, 9.5, 8.5, 7,
              6, 4.5, 5.5, 3.5, 4.5, 2.5, 3.5, 2, 3, 2.5, 3.5, 3, 4.5, 4, 5.5, 5, 6.5, 6, 7.5, 7])
x = np.arange(len(f))
phi = np.array([f[max(0, i - 1):i + 2].min() for i in x])
b.plot(x, f, color=gs.BLACK, lw=1.3, marker='o', ms=2.2, label='f')
b.plot(x, phi, color=C['A'], lw=1.3, marker='o', ms=2.2, label='Φ（β = ∞）')
note(b, '幅1の障壁は消える', (6, 7.1), (9.5, 2.6), C['A'])
note(b, '広い障壁は残る', (17.6, 10.1), (27.5, 11.4))
bare(b, '解（隣どうしが近傍）', '評価値')
b.set_ylim(-0.6, 12.3)
b.legend(loc='lower left', ncol=2, borderaxespad=0.2, handlelength=1.6, columnspacing=1.0)
b.set_title('(b) 地形の変化（模式図）', loc='left')
gs.save(fig, OUT, 'illust_A')

# ---- 平滑化B: 2ホップの対もカットに数える ------------------------------------------------------------
fig, a, b = pair()
pos = {'a': (0.45, 2.55), 'b': (0.25, 1.25), 'k': (1.35, 1.85), 'c': (1.2, 0.45),
       'j': (2.95, 2.2), 'p': (3.85, 2.7), 'm': (3.75, 1.3), 'n': (2.85, 0.6)}
side = {'a': 0, 'b': 0, 'k': 0, 'c': 0, 'j': 1, 'p': 1, 'm': 1, 'n': 1}
edges = [('a', 'k'), ('b', 'k'), ('a', 'b'), ('b', 'c'), ('k', 'j'), ('c', 'n'), ('j', 'p'), ('j', 'm'), ('m', 'n')]
adj = {v: set() for v in pos}
for u, v in edges:
    adj[u].add(v); adj[v].add(u)
two = sorted({tuple(sorted((u, v))) for k in pos for u in adj[k] for v in adj[k] if u < v and side[u] != side[v]})
for u, v in two:
    a.add_patch(FancyArrowPatch(pos[u], pos[v], connectionstyle='arc3,rad=0.22', arrowstyle='-', color=C['B'],
                                lw=1.1, ls=(0, (3, 2)), zorder=1))
for u, v in edges:
    cut = side[u] != side[v]
    a.plot(*zip(pos[u], pos[v]), color=gs.BLACK, lw=2.4 if cut else 1.0, zorder=2)
for v, (px, py) in pos.items():
    a.scatter([px], [py], s=150, color='#ffffff' if side[v] else '#bdbdbd', edgecolors=gs.BLACK, linewidths=1.0, zorder=3)
a.axvline(2.1, color=GREY, lw=0.9, ls=(0, (1, 2)), zorder=0)
a.text(0.75, 3.05, 'V₁', ha='center', fontsize=9); a.text(3.4, 3.05, 'V₂', ha='center', fontsize=9)
a.set_xlim(-0.15, 4.25); a.set_ylim(-0.75, 3.3)
a.set_xticks([]); a.set_yticks([]); a.grid(False)
for s in a.spines.values():
    s.set_visible(False)
ncut = sum(side[u] != side[v] for u, v in edges)
a.legend(handles=[Line2D([], [], color=gs.BLACK, lw=2.4, label=f'またがる辺（{ncut} 本）'),
                  Line2D([], [], color=C['B'], lw=1.1, ls=(0, (3, 2)), label=f'またがる2ホップの対（{len(two)} 組）')],
         loc='lower center', ncol=1, borderaxespad=0.0, handlelength=2.4)
a.set_title('(a) 共通の隣接頂点をもつ対も数える', loc='left')

u = np.linspace(0, 1, 400)
f = np.round(14 * (u - 0.64) ** 2 * 1.6) + 2          # 同点（平ら）の多い元の地形
f2 = 26 * (u - 0.47) ** 2 + 2.3                       # 2ホップのグラフでの地形（最小の位置が違う）
lam = 0.5
phi = (1 - lam) * f + lam * f2
b.plot(u, f, color=gs.BLACK, lw=1.3, label='f')
b.plot(u, phi, color=C['B'], lw=1.3, label='Φ（λ = 0.5）')
i0 = int(np.where(f == f.min())[0].mean()); i1 = int(phi.argmin())
b.scatter([u[i0]], [f[i0] - 0.45], marker='^', s=22, color=gs.BLACK, zorder=3)
b.scatter([u[i1]], [phi[i1] - 0.45], marker='^', s=22, color=C['B'], zorder=3)
note(b, '平らな部分に傾きがつく', (0.2, phi[80] + 0.1), (0.46, 8.3), C['B'])
note(b, '最小の位置はずれる', (u[i1], phi[i1] - 0.75), (0.47, 0.55), C['B'])
bare(b, '解', '評価値')
b.set_ylim(-0.1, 11.5); b.set_xlim(0.0, 1.0)
b.legend(loc='upper right', ncol=1, borderaxespad=0.0, handlelength=1.6)
b.set_title('(b) 地形の変化（模式図）', loc='left')
gs.save(fig, OUT, 'illust_B')

# ---- 平滑化C: 暫定解へ引き寄せる項を加える ----------------------------------------------------------
u = np.linspace(0, 1, 500)
f = 3.2 - 2.0 * np.exp(-((u - 0.27) / 0.10) ** 2) - 2.7 * np.exp(-((u - 0.74) / 0.09) ** 2) \
    + 0.22 * np.sin(2 * np.pi * 9 * u + 0.4) + 0.12 * np.sin(2 * np.pi * 21 * u + 1.1)
gam = 3.4
iL = int(f[:250].argmin()); iR = int(f.argmin())
fig, a, b = pair()
for ax, i, title in ((a, iL, '(a) 暫定解 x* が左の谷にあるとき'), (b, iR, '(b) 暫定解が右の谷に更新されたあと')):
    pen = gam * np.abs(u - u[i])
    ax.plot(u, f, color=gs.BLACK, lw=1.3, label='f')
    ax.plot(u, pen, color=GREY, lw=1.0, ls=(0, (4, 2)), label='γ ×（x* からの距離）')
    ax.plot(u, f + pen, color=C['C'], lw=1.3, label='Φ')
    ax.scatter([u[i]], [f[i]], s=26, color=gs.BLACK, zorder=3)
    ax.text(u[i], f[i] - 0.42, 'x*', ha='center', va='top', fontsize=9)
    bare(ax, '解', '評価値')
    ax.set_ylim(-0.75, 6.3); ax.set_xlim(0, 1)
    ax.set_title(title, loc='left')
a.annotate('', xy=(u[iR], f[iR] + gam * abs(u[iR] - u[iL]) - 0.08), xytext=(u[iR], f[iR] + 0.08),
           arrowprops=dict(arrowstyle='->', color=C['C'], lw=1.0))
a.text(u[iR] + 0.03, f[iR] + 0.75, '遠い谷は\n持ち上がる', color=C['C'], fontsize=8, va='center', ha='left')
h, _ = a.get_legend_handles_labels()
gs.grid_legend(fig, h, ncol=3, y=1.06)
gs.save(fig, OUT, 'illust_C')

# ---- 平滑化D: 暫定解より悪い領域を平らにつぶす（確率的トンネル法） ------------------------------------------
fig, a, b = pair()
d = np.linspace(0, 120, 400)
a.plot(d, d, color=gs.BLACK, lw=1.3, label='平滑化なし')
for g, col in zip((0.003, 0.01, 0.03, 0.1), gs.WARM[:2] + gs.COOL[:2]):
    a.plot(d, (1 - np.exp(-g * d)) / g, color=col, lw=1.2, label=f'g = {g:g}')
a.set_xlim(0, 120); a.set_ylim(0, 120)
a.set_xlabel('f(x) − f(x*)'); a.set_ylabel('Φ(x) / g')
a.legend(loc='upper left', ncol=1, borderaxespad=0.2, handlelength=1.6)
a.set_title('(a) 変換の形（1/g で頭打ち）', loc='left')

u = np.linspace(0, 1, 500)
f = 5.2 - 4.4 * np.exp(-((u - 0.24) / 0.10) ** 2) - 5.0 * np.exp(-((u - 0.78) / 0.085) ** 2) \
    + 0.9 * np.exp(-((u - 0.52) / 0.12) ** 2) + 0.25 * np.sin(2 * np.pi * 8 * u + 0.9)
i = int(f[:250].argmin())
dlt = f - f[i]
g = 0.55
phi = (1 - np.exp(-g * dlt)) / g
b.plot(u, dlt, color=gs.BLACK, lw=1.3, label='f − f(x*)')
b.plot(u, phi, color=C['D'], lw=1.3, label='Φ / g')
b.axhline(1 / g, color=C['D'], lw=0.7, ls=(0, (1, 2)))
b.text(0.005, 1 / g + 0.12, '1/g', color=C['D'], fontsize=8, va='bottom')
b.scatter([u[i]], [0], s=26, color=gs.BLACK, zorder=3)
b.text(u[i], -0.3, 'x*', ha='center', va='top', fontsize=9)
note(b, '高い障壁ほど低くつぶれる', (0.52, phi[260] + 0.05), (0.5, 3.4), C['D'])
bare(b, '解', '評価値')
b.set_ylim(-1.5, 7.4); b.set_xlim(0, 1)
b.legend(loc='upper right', ncol=2, borderaxespad=0.0, handlelength=1.6, columnspacing=1.0)
b.set_title('(b) 地形の変化（模式図）', loc='left')
gs.save(fig, OUT, 'illust_D')

# ---- 徐冷: 逆温度を直線的に上げる ------------------------------------------------------------------
fig, a, b = pair()
s = np.linspace(0, 1, 400)
cols = gs.WARM[:2] + gs.COOL[:3]
a.plot(s, np.ones_like(s), color=gs.BLACK, lw=1.8, label='定温')
b.plot(s, np.ones_like(s), color=gs.BLACK, lw=1.8)
for lam0, col in zip((0.2, 0.4, 0.6, 0.8, 1.0), cols):
    inv = 1 - lam0 * (1 - s)
    a.plot(s[inv > 0], 1 / inv[inv > 0], color=col, lw=1.2, label=f'徐冷 λ₀ = {lam0:g}')
    b.plot(s, inv, color=col, lw=1.2)
a.set_yscale('log'); a.set_ylim(0.9, 30)
a.set_yticks([1, 2, 5, 10, 20]); a.set_yticklabels(['1', '2', '5', '10', '20']); a.minorticks_off()
a.set_xlim(0, 1); b.set_xlim(0, 1); b.set_ylim(0, 1.08)
a.set_xlabel('n /（全ステップ数）'); b.set_xlabel('n /（全ステップ数）')
a.set_ylabel('温度（最終温度 T との比）'); b.set_ylabel('逆温度（最終値との比）')
a.set_title('(a) 温度', loc='left'); b.set_title('(b) 逆温度', loc='left')
h, _ = a.get_legend_handles_labels()
gs.grid_legend(fig, h, ncol=6, y=1.06)
gs.save(fig, OUT, 'illust_cool')
print('ok')
