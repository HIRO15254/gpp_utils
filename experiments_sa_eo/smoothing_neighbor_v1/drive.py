"""平滑化 第1段（smoothing_neighbor_v1）を最初から最後まで流す。途中で止まっても同じコマンドで続きから回る。

    python drive.py <bin ディレクトリ> <出力ディレクトリ> [--max-steps N] [--limit-graphs K] [--eo-deadline-hours H]

計画の正本: https://claude.ai/artifact/156aPzW8TSZ8fJyQprR22E
ベースライン（AGENTS.md）から外れる点: グラフシード1〜7、D=40・80 と N=1000〜4000、10^8 ステップ、
実行シード 100〜163、Θ* 付近だけの温度、平滑化、補正済み Flip EO（乗算型 alpha=0.3）を τ_ref の1点だけ。

1. 予備走査: 平滑化なしを Θ_ref±0.30（0.05刻み13点）× 実行シード0〜31。最適が端なら、その側へ3点ずつ広げる（2回まで）
2. 本計算: グラフごとの Θ*±0.10（5点）で、平滑化なし・B・C・D を実行シード100〜163。D は g = 0.07/Δ̄
3. EO: τ_ref の1点を実行シード100〜163（gpp で計算）
"""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

ALPHA = 0.05
# (N, D) -> (Θ_ref, τ_ref)。既存 10^8・グラフシード0・Flip の最適値（analysis_ge2000_v1/final_1e8.csv ほか）
CONDS = {
    (2000, 40): (1.10, 0.90),
    (2000, 20): (0.80, 0.95),
    (2000, 10): (0.35, 1.05),
    (1000, 40): (0.95, 0.95),
    (4000, 40): (1.15, 0.90),
    (4000, 80): (1.45, 0.70),
}
GRAPH_SEEDS = list(range(8))
SCAN_SEEDS = list(range(32))
MAIN_SEEDS = list(range(100, 164))
TWOHOP_LAM, REFPULL_GAMMA, STUN_S = 0.05, 0.01, 0.07


def grid(center, lo, hi):
    """center + 0.05*k（k = lo..hi）を小数2桁に丸める。"""
    return [round(center + 0.05 * k, 2) for k in range(lo, hi + 1)]


def pilot_spec(path, n, d, graph_seeds, thetas, smoothers, seeds, steps):
    lines = [f"alpha = {ALPHA}", f"max_steps = {steps}", f"run_seeds = {seeds}",
             'neighborhoods = ["flip"]', f"thetas = {thetas}", ""]
    for g in graph_seeds:
        lines += ["[[graphs]]", 'kind = "geometric"', f"node_count = {n}",
                  f"expected_degree = {float(d)}", f"seed = {g}", ""]
    for kind, key, val in smoothers:
        lines += ["[[smoothers]]", f'kind = "{kind}"'] + ([f"{key} = {float(val)!r}"] if key else []) + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def eo_spec(path, n, d, graph_seeds, tau, steps):
    path.write_text(f"""schema_version = 1
name = "smoothing-neighbor-v1-eo-n{n}-d{d}"
run_seeds = {MAIN_SEEDS}
neighborhoods = ["flip"]

[problem]
alpha = {ALPHA}

[budget]
max_steps = {steps}

[measurement]
schedule = "logarithmic"
basin = "real"
best_basin = true
max_basin_steps = 10000
diagnostics = false

[[graphs]]
kind = "geometric"
node_counts = [{n}]
expected_degrees = [{float(d)}]
seeds = {graph_seeds}

[[solvers]]
kind = "eo"
taus = [{tau}]
fitnesses = [{{ kind = "multiplicative", params = {{ alpha = 0.3 }} }}]
""", encoding="utf-8")


def read_scan(dirs):
    """(グラフシード, Θ) -> ({実行シード: 最終の basin_best}, {実行シード: f_cur - f_best})。"""
    table = {}
    for p in dirs:
        for line in open(p / "results.jsonl", encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            best, gap = table.setdefault((r["graph"]["seed"], round(r["theta"], 2)), ({}, {}))
            best[r["seed"]] = r["basin_best"][-1]
            gap[r["seed"]] = r["f_cur"][-1] - r["f_best"][-1]
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bindir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-steps", type=int, default=100_000_000)
    ap.add_argument("--limit-graphs", type=int, default=8)
    ap.add_argument("--eo-deadline-hours", type=float, default=7.0, help="開始からこの時間を過ぎたら新しい EO を始めない")
    a = ap.parse_args()
    t0 = time.time()
    gs = GRAPH_SEEDS[:a.limit_graphs]
    specs = a.out / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    exe = ".exe" if os.name == "nt" else ""
    pilot_bin, gpp_bin = (str((a.bindir / (b + exe)).resolve()) for b in ("gpp-pilot", "gpp"))

    def pilot(name):
        subprocess.run([pilot_bin, "run", "--spec", str(specs / f"{name}.toml"), "--out", str(a.out / name)], check=True)
        print(f"[{(time.time() - t0) / 3600:.2f} h] done {name}", flush=True)

    none = ("none", None, None)
    meta = {}
    for (n, d), (tref, _) in CONDS.items():
        name = f"scan_n{n}_d{d}"
        pilot_spec(specs / f"{name}.toml", n, d, gs, grid(tref, -6, 6), [none], SCAN_SEEDS, a.max_steps)
        pilot(name)
        for g in gs:
            dirs, ths = [a.out / name], grid(tref, -6, 6)
            for extra in range(3):
                tab = read_scan(dirs)
                mean = {t: statistics.mean(tab[(g, t)][0].values()) for t in ths}
                star = min(ths, key=lambda t: (mean[t], t))
                edge = -1 if star == ths[0] else 1 if star == ths[-1] else 0
                if edge == 0 or extra == 2:
                    break
                add = grid(ths[0], -3, -1) if edge < 0 else grid(ths[-1], 1, 3)
                ext = f"scan_n{n}_d{d}_g{g}_ext{extra + 1}"
                pilot_spec(specs / f"{ext}.toml", n, d, [g], add, [none], SCAN_SEEDS, a.max_steps)
                pilot(ext)
                dirs.append(a.out / ext)
                ths = sorted(ths + add)
            gap = statistics.mean(tab[(g, star)][1].values())
            if gap <= 0:
                raise SystemExit(f"Δ̄<=0: n={n} d={d} g={g}")
            meta[f"n{n}_d{d}_g{g}"] = {"theta_ref": tref, "theta_star": star, "gap_mean": gap,
                                       "stun_g": STUN_S / gap, "at_edge": bool(edge), "scan_mean": mean}
    (a.out / "scan_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    for (n, d) in CONDS:
        for g in gs:
            m = meta[f"n{n}_d{d}_g{g}"]
            name = f"main_n{n}_d{d}_g{g}"
            pilot_spec(specs / f"{name}.toml", n, d, [g], grid(m["theta_star"], -2, 2),
                       [none, ("twohop", "lam", TWOHOP_LAM), ("refpull", "gamma", REFPULL_GAMMA),
                        ("stun", "g", m["stun_g"])], MAIN_SEEDS, a.max_steps)
            pilot(name)

    for (n, d), (_, tau) in CONDS.items():
        left = a.eo_deadline_hours * 3600 - (time.time() - t0)
        if left <= 0:
            print("EO deadline reached", flush=True)
            raise SystemExit(3)
        name = f"eo_n{n}_d{d}"
        eo_spec(specs / f"{name}.toml", n, d, gs, tau, a.max_steps)
        subprocess.run([gpp_bin, "run", str(specs / f"{name}.toml"), "--root", str(a.out / "eo_root")], check=True)
        print(f"[{(time.time() - t0) / 3600:.2f} h] done {name}", flush=True)


if __name__ == "__main__":
    main()
