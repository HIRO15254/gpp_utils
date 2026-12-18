"""比較対象（既存の 10^8 結果）の抽出と、平滑化なし（s1_none）との一致確認（標準ライブラリのみ）。

    python extract_baseline.py <gpp の root> <conditions.tsv> <mulflip の means.csv> <本実験の結果ディレクトリ>

対象は N=2000, D=40, グラフシード0 の random / geometric、実行シード 0〜31:
    定温SA Flip・Swap（81 Θ）、EO Swap（修正なし、61 τ）… 条件IDは figs_scale1e8_v1/conditions.tsv
    EO Flip（補正済み、乗算型 α_m=0.3、61 τ）         … 条件IDは analysis_mulflip1e8_v1/means.csv
補正なしの EO Flip は含めない。f は保存された分割とグラフから f = cut + 0.05 * (|V1|-|V2|)^2 で計算し直す。
出力は agg/baseline_final.csv.gz, agg/baseline_trace_mean.csv.gz, agg/check_none_vs_baseline.txt。
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from aggregate_main import OUT, gz_writer

ALPHA = 0.05
GRAPH = {}


def graph(root, gid):
    if gid not in GRAPH:
        g = json.loads((root / "graphs" / f"{gid}.json").read_text())
        adj = [0] * 2000
        edges = set()
        for u, v in g["edges"]:
            edges.add((min(u, v), max(u, v)))
        assert len(edges) == len(g["edges"])
        for u, v in edges:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        GRAPH[gid] = adj
    return GRAPH[gid]


def objective(adj, hexstr):
    x = int.from_bytes(bytes.fromhex(hexstr), "little")  # 頂点 v は下位から v ビット目
    cut = sum((adj[v] & ~x).bit_count() for v in range(2000) if x >> v & 1)
    return round(cut + ALPHA * (2000 - 2 * x.bit_count()) ** 2, 6)


def load(job):
    root, cid, gid = job
    adj = graph(root, gid)
    out = []
    for seed in range(32):
        d = json.loads((root / "runs" / cid / f"seed_{seed}.json").read_text())
        assert d["termination"] == "step_limit" and d["completed_steps"] == 10**8, (cid, seed)
        rec = d["records"]
        last = rec[-1]
        pool = d["partitions"]["hex"]
        out.append(([r["step"] for r in rec], [r["basin_best"]["real"] for r in rec],
                    [r["basin_real"]["real"] for r in rec],
                    objective(adj, pool[last["best_solution"]]), objective(adj, pool[last["current_solution"]])))
    return out


def main():
    root, conds, mul, res = map(Path, sys.argv[1:5])
    jobs, gids = {}, {}
    for r in csv.DictReader(open(conds, encoding="utf-8"), delimiter="\t"):
        if int(r["n"]) == 2000 and int(float(r["d"])) == 40:
            gids[r["kind"]] = r["graph_id"]
            if (r["method"], r["nb"]) != ("eo", "flip"):
                jobs[(r["method"], r["nb"], r["kind"], round(float(r["param"]), 2))] = r["cond_id"]
    for r in csv.DictReader(open(mul, encoding="utf-8")):
        if int(r["n"]) == 2000 and int(float(r["d"])) == 40:
            jobs[("eo", "flip", r["kind"], round(float(r["tau"]), 2))] = r["condition_id"]
    assert len(jobs) == 568 and len(set(jobs.values())) == 568, len(jobs)
    ks = sorted(jobs)
    with ProcessPoolExecutor(8) as ex:
        data = dict(zip(ks, ex.map(load, [(root, jobs[k], gids[k[2]]) for k in ks], chunksize=4)))
    head = ["method", "neighborhood", "graph_kind", "param"]
    with gz_writer(OUT / "baseline_final.csv.gz") as a, gz_writer(OUT / "baseline_trace_mean.csv.gz") as b:
        wa, wb = csv.writer(a), csv.writer(b)
        wa.writerow(head + ["seed", "basin_best", "basin_cur", "f_best", "f_cur"])
        wb.writerow(head + ["step", "basin_best_mean", "basin_cur_mean", "count"])
        for k in ks:
            runs = data[k]
            steps = runs[0][0]
            assert len(steps) == 74 and all(r[0] == steps for r in runs), k
            for seed, r in enumerate(runs):
                wa.writerow(list(k) + [seed, r[1][-1], r[2][-1], r[3], r[4]])
            for i, st in enumerate(steps):
                wb.writerow(list(k) + [st, sum(r[1][i] for r in runs) / 32, sum(r[2][i] for r in runs) / 32, 32])
    lines, ok_all = ["s1_none（本実験、Graviton）と既存 scale1e8_v1 の定温SA（平滑化なし、10^8）の一致確認",
                     f"root = {root}", "f の許容差 1e-6（表示丸め）、basin は完全一致で判定", ""], True
    for kind, th in (("random", 0.05), ("geometric", 1.1)):
        for nb in ("flip", "swap"):
            k = ("sa", nb, kind, th)
            fin = tr = npts = fok = n = 0
            bad = []
            for line in open(res / f"s1_none_{kind}_{nb}" / "results.jsonl", encoding="utf-8"):
                r = json.loads(line)
                assert (r["graph"]["kind"], r["neighborhood"], r["theta"], r["smoother"]["kind"]) == (kind, nb, th, "none")
                b = data[k][r["seed"]]
                n += 1
                assert r["steps"] == b[0]
                e = [x == y and u == v for x, y, u, v in zip(r["basin_best"], b[1], r["basin_cur"], b[2])]
                fin += e[-1]
                tr += all(e)
                npts += sum(e)
                fok += abs(r["f_best"][-1] - b[3]) < 1e-6 and abs(r["f_cur"][-1] - b[4]) < 1e-6
                if not all(e):
                    bad.append((r["seed"], r["steps"][e.index(False)]))
            ok = n == fin == tr == fok == 32
            ok_all &= ok
            lines += [f"{kind} {nb} Θ={th}: {'完全一致' if ok else '不一致あり'}",
                      f"  条件ID {jobs[k]}",
                      f"  最終 basin_best・basin_cur 一致 {fin}/{n} シード、全74計測点で一致 {tr}/{n} シード"
                      f"（計測点 {npts}/{n * 74}）、最終 f_best・f_cur 一致 {fok}/{n} シード"]
            if bad:
                lines.append(f"  不一致 (seed, 最初にずれた step): {bad}")
    lines += ["", "結論: " + ("4条件・128実行すべて完全一致" if ok_all else "不一致あり（上を参照）")]
    (OUT / "check_none_vs_baseline.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
