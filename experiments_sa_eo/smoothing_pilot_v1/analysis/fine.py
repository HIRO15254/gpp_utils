"""確認実験3（細かい温度格子）の集計。使い方: python3 fine.py <results.jsonl>..."""
import json, sys, math, statistics as st
from collections import defaultdict
v = defaultdict(lambda: defaultdict(dict))
for src in sys.argv[1:]:
    for line in open(src):
        r = json.loads(line); sm = r['smoother']
        g = sm.get('g')
        v[(int(r['graph']['d']), sm['kind'], g)][round(r['theta'], 2)][r['seed']] = r['basin_best'][-1]
def ms(x): return st.mean(x), st.stdev(x) / math.sqrt(len(x))
def cv(th):
    seeds = sorted(next(iter(th.values()))); A, B = seeds[::2], seeds[1::2]; out = []
    for tr, te in ((A, B), (B, A)):
        bt = min(th, key=lambda t: sum(th[t][s] for s in tr)); out += [th[bt][s] for s in te]
    return ms(out)
for d in sorted({k[0] for k in v}):
    res = {}
    for k in sorted(k for k in v if k[0] == d):
        th = v[k]; bt = min(th, key=lambda t: st.mean(th[t].values()))
        res[k] = (bt, ms(list(th[bt].values())), cv(th))
    base = [res[k] for k in res if k[1] == 'none'][0]
    for k, (bt, (m, se), (mc, sc)) in res.items():
        z = (mc - base[2][0]) / math.hypot(sc, base[2][1])
        print(f'D={d:2d} {k[1]:5s} g={k[2]} bestΘ={bt:+.2f} best={m:7.2f}({se:.2f}) CV={mc:7.2f}({sc:.2f}) {100*(mc-base[2][0])/base[2][0]:+6.1f}% z={z:+.2f}')
