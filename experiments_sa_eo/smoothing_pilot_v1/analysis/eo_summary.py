"""gpp の EO ベースライン（export の runs.tsv / traces.tsv）から analyze.py 用の eo_base.json を作る。
使い方: python3 eo_summary.py <export ディレクトリ> <eo_base.json>
final: 'kind|D|nb|tau' -> シード順の最終 f(y(x*))、best: 'kind|D|nb' -> [最適τ, 平均, 標準誤差]、
trace: 最適τでの 'kind|D|nb|tau' -> {step: f(y(x*)) の平均}"""
import csv, json, math, sys, statistics as st
from collections import defaultdict
EXP, OUT = sys.argv[1], sys.argv[2]
key_of, final = {}, defaultdict(dict)
for r in csv.DictReader(open(f'{EXP}/runs.tsv'), delimiter='\t'):
    k = f"{r['graph_kind']}|{int(float(r['expected_degree']))}|{r['neighborhood']}|{float(r['tau'])}"
    key_of[r['condition_id']] = k
    final[k][int(r['seed'])] = float(r['final_basin_real_from_best'])
final = {k: [v[s] for s in sorted(v)] for k, v in final.items()}
best = {}
for k, v in final.items():
    g = k.rsplit('|', 1)[0]; tau = float(k.rsplit('|', 1)[1]); m = st.mean(v)
    if g not in best or m < best[g][1] - 1e-12:
        best[g] = [tau, m, st.stdev(v) / math.sqrt(len(v))]
want = {k for k in final if k.rsplit('|', 1)[0] in best and float(k.rsplit('|', 1)[1]) == best[k.rsplit('|', 1)[0]][0]}
acc = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(f'{EXP}/traces.tsv'), delimiter='\t'):
    k = key_of.get(r['condition_id'])
    if k in want and r['basin_real_from_best'] != '':
        acc[k][r['step']].append(float(r['basin_real_from_best']))
trace = {k: {s: st.mean(v) for s, v in sorted(d.items(), key=lambda x: int(x[0]))} for k, d in acc.items()}
json.dump({'final': final, 'best': best, 'trace': trace}, open(OUT, 'w'))
print(len(final), 'conditions;', len(best), 'groups')
