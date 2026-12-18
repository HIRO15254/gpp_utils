"""平滑化 本実験 v1 の仕様ファイルを作る。

    python make_specs.py stage1 <outdir>              # 平滑化なしを Θ* で32実行（確認と Δ̄ の測定）
    python make_specs.py stage2 <outdir> <stage1.jsonl> # 平滑化A〜Dの本計算（Θ* と Δ̄ から作る）

問題例は N=2000, D=40, グラフシード0 の random / geometric × Flip / Swap。
Θ* は既存 scale1e8_v1 の 10^8 で平滑化なしの最適値（optimum_1e8.csv）。
温度は T = 10^round(Θ, 2)（gpp-pilot 側）なので Θ は小数2桁に丸めて書く。
"""
import json
import statistics
import sys
from pathlib import Path

ALPHA = 0.05
MAX_STEPS = 100_000_000
SEEDS = list(range(32))
# (kind, neighborhood) -> Θ*（scale1e8_v1, 平滑化なし SA, 10^8）
THETA_STAR = {
    ("random", "flip"): 0.05,
    ("random", "swap"): 0.05,
    ("geometric", "flip"): 1.10,
    ("geometric", "swap"): 1.10,
}
SOFTMIN_BETA = [1.0, 2.0, 4.0, 8.0, "inf"]
TWOHOP_LAM = [0.05, 0.1, 0.2, 0.3, 0.5]
REFPULL_GAMMA = [0.003, 0.01, 0.02, 0.03, 0.05]
STUN_S = [0.03, 0.05, 0.07, 0.09, 0.12, 0.15]  # g = s / Δ̄


def thetas(center, lo, hi):
    """center + 0.05*k (k = lo..hi) を小数2桁に丸める。"""
    return [round(center + 0.05 * k, 2) for k in range(lo, hi + 1)]


def fmt(v):
    return '"inf"' if v == "inf" else repr(float(v))


def write(path, kind, nb, ths, smoothers, header):
    lines = [f"# {header}", f"alpha = {ALPHA}", f"max_steps = {MAX_STEPS}",
             f"run_seeds = {SEEDS}", f'neighborhoods = ["{nb}"]',
             f"thetas = {ths}", "", "[[graphs]]", f'kind = "{kind}"',
             "node_count = 2000", "expected_degree = 40.0", "seed = 0", ""]
    for name, key, val in smoothers:
        lines.append("[[smoothers]]")
        lines.append(f'kind = "{name}"')
        if key:
            lines.append(f"{key} = {fmt(val)}")
        lines.append("")
    Path(path).write_text("\n".join(lines))
    return len(ths) * len(smoothers) * len(SEEDS)


def stage1(outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    total = 0
    for (kind, nb), ts in THETA_STAR.items():
        total += write(out / f"s1_none_{kind}_{nb}.toml", kind, nb, [ts],
                       [("none", None, None)], f"stage1: 平滑化なし {kind} {nb} Θ*={ts}")
    print("stage1 jobs", total)


def gap_by_problem(jsonl):
    gaps = {}
    for line in open(jsonl):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = (r["graph"]["kind"], r["neighborhood"])
        gaps.setdefault(k, []).append(r["f_cur"][-1] - r["f_best"][-1])
    return {k: statistics.mean(v) for k, v in gaps.items()}


def stage2(outdir, s1_jsonls):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    gaps = {}
    for j in s1_jsonls:
        gaps.update(gap_by_problem(j))
    total = 0
    meta = {}
    for (kind, nb), ts in THETA_STAR.items():
        d = gaps[(kind, nb)]
        if d <= 0:
            raise SystemExit(f"Δ̄<=0 for {kind} {nb}: {d}")
        abc = ([("softmin", "beta", b) for b in SOFTMIN_BETA]
               + [("twohop", "lam", l) for l in TWOHOP_LAM]
               + [("refpull", "gamma", g) for g in REFPULL_GAMMA])
        total += write(out / f"s2_abc_{kind}_{nb}.toml", kind, nb, thetas(ts, -5, 5), abc,
                       f"stage2: 平滑化A〜C {kind} {nb} Θ*={ts}±0.25")
        gs = [s / d for s in STUN_S]
        total += write(out / f"s2_d_{kind}_{nb}.toml", kind, nb, thetas(ts, -12, 2),
                       [("stun", "g", g) for g in gs],
                       f"stage2: 平滑化D {kind} {nb} Θ*-0.6〜+0.1, Δ̄={d:.3f}, s={STUN_S}")
        meta[f"{kind}_{nb}"] = {"theta_star": ts, "gap_mean": d, "stun_s": STUN_S, "stun_g": gs}
    (out / "stage2_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("stage2 jobs", total)


if __name__ == "__main__":
    if sys.argv[1] == "stage1":
        stage1(sys.argv[2])
    else:
        stage2(sys.argv[2], sys.argv[3:])
