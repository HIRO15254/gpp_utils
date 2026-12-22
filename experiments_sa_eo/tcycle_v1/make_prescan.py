"""サーマルサイクリング v1 の予備走査の仕様を作る。

    python make_prescan.py <outdir>

幾何的 N=2000、D=5・10・20・40（D=5 は 12/22 に追加）、グラフシード0、Flip、10^8 ステップ、実行シード0〜31。
- tcycle: 加熱温度 Θ_h = Θ* + {-0.2, 0, +0.2, ..., +1.0}（7点）× len {1e3, 1e4, 1e5} × decay {なし, あり}
- cool（徐冷, 終温 Θ）: Θ = Θ* + {-0.4, ..., +0.2}（0.1刻み7点）× lam0 {0.6, 0.8, 1.0}
Θ* は既存 10^8 の定温SA の最適値（basin_trans/figs/optimum_1e8.csv, グラフシード0）。
定温SA・平滑化D・EO は実験3（smoothing_neighbor_v1）の結果を使う。
"""
import sys
from pathlib import Path

THETA_STAR = {5: -0.10, 10: 0.35, 20: 0.80, 40: 1.10}
SEEDS = list(range(32))


def head(d, thetas, note):
    return [f"# {note}", "alpha = 0.05", "max_steps = 100000000",
            f"run_seeds = {SEEDS}", 'neighborhoods = ["flip"]',
            f"thetas = {[round(t, 2) for t in thetas]}", "",
            "[[graphs]]", 'kind = "geometric"', "node_count = 2000",
            f"expected_degree = {float(d)}", "seed = 0", ""]


def main(outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    total = 0
    for d, ts in THETA_STAR.items():
        th = [ts + 0.2 * k for k in range(-1, 6)]
        lines = head(d, th, f"tcycle prescan D={d} Θ*={ts}")
        n = 0
        for length in (1000, 10000, 100000):
            for decay in ("false", "true"):
                lines += ["[[smoothers]]", 'kind = "tcycle"', f"len = {length}",
                          f"decay = {decay}", ""]
                n += 1
        (out / f"pre_tcycle_d{d}.toml").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        total += n * len(th) * len(SEEDS)
        tc = [ts + 0.1 * k for k in range(-4, 3)]
        lines = head(d, tc, f"cool prescan D={d} Θ*={ts}")
        for lam0 in (0.6, 0.8, 1.0):
            lines += ["[[smoothers]]", 'kind = "cool"', f"lam0 = {lam0}", ""]
        (out / f"pre_cool_d{d}.toml").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        total += 3 * len(tc) * len(SEEDS)
    print("jobs", total)


if __name__ == "__main__":
    main(sys.argv[1])
