"""研究用グラフの共通書式 (M1中間論文スタイル準拠)。

使い方:
    import gpp_style as gs          # import するだけで rcParams が設定される
    fig, ax = gs.single()           # 単体図
    fig, axes = gs.grid(5, 4)       # 全問題例グリッド
    ax.plot(x, y, **gs.line('sa', 'swap'))
    gs.log_steps(ax); gs.plain_log_y(ax)
    gs.save(fig, out_dir, 'name')   # PNG と PDF を両方出力

ルール:
- 図にタイトル(suptitle)は付けない。説明は本文/Notion側に書く。グリッドの各パネルは左上に「N = …, D = …」。
- フォント Noto Sans CJK JP 9pt (無ければ IPAゴシック)。上・右の軸線なし、薄い実線グリッド、枠なし凡例。
- 手法の色・近傍の線種・軸ラベルはこのモジュールの定数を使う。
- ステップ数を横軸にとる図（時間経過・推移の図）は横軸を対数にする（log_steps）。ステップ 0 の点は描かない。
  線形の横軸は使わない（2026-11-16 利用者の指示で統一）。
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter

# ---- フォント ---------------------------------------------------------------------------------
_FONT_FILES = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    'C:/Windows/Fonts/NotoSansJP-VF.ttf',
    '/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf',
]
for _p in _FONT_FILES:
    if os.path.exists(_p):
        try: _fm.fontManager.addfont(_p)
        except Exception: pass

FONT_SIZE = 9
plt.rcParams.update({
    'font.family': ['Noto Sans CJK JP', 'Noto Sans JP', 'IPAGothic', 'Yu Gothic', 'Meiryo', 'Hiragino Sans', 'DejaVu Sans'],
    'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE, 'axes.labelsize': FONT_SIZE,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#777',
    'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'grid.linestyle': '-',
    'axes.titlelocation': 'left', 'lines.linewidth': 1.5,
    'figure.dpi': 150, 'savefig.dpi': 150, 'savefig.bbox': 'tight', 'axes.unicode_minus': True,
    'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
})

# ---- 色・線種 -----------------------------------------------------------------------------------
BLACK = '#2b2b2b'
COLOR = {'sa': BLACK, 'eo': '#1f6fd1', 'eosa': '#d0312d'}
NAME = {'sa': 'SA', 'eo': 'EO', 'eosa': 'EO-SA'}
LS = {'flip': '-', 'swap': (0, (4, 2))}
# パラメータを最適値からずらした系列 (近い -> 遠い)
WARM = ['#8e1230', '#d0312d', '#d9661a', '#8a6a00']   # 小さい側
COOL = ['#283c9c', '#2f7fd0', '#118c8c', '#4a8f2c']   # 大きい側
CMAP_SEQ = 'viridis_r'   # 打ち切りステップ等の順序付き系列
CMAP_HEAT = 'magma'      # ヒートマップ

# ---- 軸ラベル -----------------------------------------------------------------------------------
XL_STEP = 'n'
YL = {'best': 'f(y(x*))', 'cur': 'f(y(xₙ))', 'fx_best': 'f(x*)', 'fx_cur': 'f(xₙ)', 'gap': 'f* からの差 [%]'}
PSYM = {'sa': 'Θ', 'eo': 'τ'}
PLAB = {'sa': 'Θ = log₁₀T', 'eo': 'τ'}

# ---- 図サイズ -----------------------------------------------------------------------------------
SIZE_SINGLE = (5.6, 3.8)
SIZE_SMALL = (4.13, 3.1)


def line(method, nb='swap', **kw):
    """手法・近傍に対応する plot の引数。"""
    d = dict(color=COLOR[method], ls=LS[nb], lw=1.5, label=f'{NAME[method]} {nb.capitalize()}')
    d.update(kw); return d


def single(size=SIZE_SINGLE, **kw):
    return plt.subplots(figsize=size, **kw)


def grid(nrows=5, ncols=4, panel=(2.75, 2.7), **kw):
    gk = {'hspace': 0.45, 'wspace': 0.3}; gk.update(kw.pop('gridspec_kw', {}))
    return plt.subplots(nrows, ncols, figsize=(panel[0] * ncols, panel[1] * nrows),
                        squeeze=False, gridspec_kw=gk, **kw)


def label_nd(ax, n, d, extra=''):
    ax.set_title(f'N = {n}, D = {d}' + (f'   {extra}' if extra else ''), loc='left')


def grid_labels(axes, xlabel, ylabel):
    for ax in axes[-1]: ax.set_xlabel(xlabel)
    for row in axes: row[0].set_ylabel(ylabel)


def grid_legend(fig, handles, ncol=None, y=0.925):
    fig.legend(handles=handles, loc='upper center', ncol=ncol or len(handles), bbox_to_anchor=(0.5, y))


def log_steps(ax, lo=1, hi=1e8):
    """ステップ数の横軸（対数）。目盛りは 10^0, 10^2, ... と上端。"""
    import math
    ax.set_xscale('log'); ax.set_xlim(lo, hi)
    ticks = [10.0 ** e for e in range(0, int(round(math.log10(hi))) + 1, 2) if lo <= 10.0 ** e <= hi]
    if hi not in ticks: ticks.append(hi)
    ax.set_xticks(ticks)


def plain_log_y(ax):
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 5, 7)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, out_dir, name, exts=('png', 'pdf')):
    os.makedirs(out_dir, exist_ok=True)
    for ext in exts: fig.savefig(os.path.join(out_dir, f'{name}.{ext}'))
    plt.close(fig)
