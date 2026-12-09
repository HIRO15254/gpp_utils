"""交差検証（32実行を偶数/奇数シードではなく前半16/後半16に分け、片方で最適Θを選び他方で評価）による
平滑化なしSAからの差[%]と z を、Notion 用のパイプ表で出す。使い方: python3 cv_table.py <agg dir> eo_base.json"""
import csv, sys, math, json, statistics as st
from collections import defaultdict
src, eo_path = sys.argv[1], sys.argv[2]
d = defaultdict(dict)
for r in csv.DictReader(open(src + '/final.csv')):
    key = (r['graph_kind'], int(float(r['d'])), r['smoother'], r['param'])
    d[key].setdefault(float(r['theta']), {})[int(r['seed'])] = float(r['basin_best'])
def cv(th):
    out = []
    for tr, te in ((range(0, 16), range(16, 32)), (range(16, 32), range(0, 16))):
        bt = min(th, key=lambda t: sum(th[t][s] for s in tr))
        out += [th[bt][s] for s in te]
    return st.mean(out), st.stdev(out) / math.sqrt(len(out))
G = [('random', 5), ('random', 10), ('random', 20), ('geometric', 5), ('geometric', 10), ('geometric', 20)]
eo = json.load(open(eo_path))['best']
base = {g: cv(d[(g[0], g[1], 'none', '')]) for g in G}
order = [('softmin', p) for p in ('0.5', '1.0', '2.0', '4.0', 'inf')] + [('twohop', p) for p in ('0.1', '0.25', '0.5', '1.0')] + \
        [('refpull', p) for p in ('0.01', '0.03', '0.1', '0.3')] + [('stun', p) for p in ('0.003', '0.01', '0.03', '0.1')]
sym = {'softmin': 'β', 'twohop': 'λ', 'refpull': 'γ', 'stun': 'g'}
hdr = '| 設定 | ' + ' | '.join(f"{'ランダム' if k == 'random' else '幾何的'} D={D}" for k, D in G) + ' |'
print(hdr); print('|' + '---|' * (len(G) + 1))
print('| 平滑化なし（交差検証値） | ' + ' | '.join(f'{base[g][0]:.1f} ± {base[g][1]:.1f}' for g in G) + ' |')
for sm, p in order:
    cells = []
    for g in G:
        m, se = cv(d[(g[0], g[1], sm, p)])
        b, bse = base[g]
        z = (m - b) / math.hypot(se, bse)
        c = f'{100 * (m - b) / b:+.1f}% ({z:+.1f})'
        cells.append(f'**{c}**' if abs(z) >= 2 else c)
    pv = '∞' if p == 'inf' else p
    print(f'| {sm} {sym[sm]}={pv} | ' + ' | '.join(cells) + ' |')
cells = []
for g in G:
    t, m, se = eo[f'{g[0]}|{g[1]}|flip']
    b, bse = base[g]
    cells.append(f'{100 * (m - b) / b:+.1f}% ({(m - b) / math.hypot(se, bse):+.1f})')
print('| EO Flip（最適τ） | ' + ' | '.join(cells) + ' |')
