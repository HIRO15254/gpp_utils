"""幾何冷却 v1 の仕様を作り、作った仕様名を空白区切りで出力する。

    python make_specs.py <結果の親> pre|main|hi|long

pre : N=2000、D=10・20・40 のグラフシード0。ratio {2.5, 5, 10, 30} × 最終温度 Θ*+{-0.3, -0.2, -0.1, 0}、
      10^8 ステップ、実行シード 0〜31。Θ* は tcycle_v1 の予備走査と同じ値。
main: tcycle_v1 の本計算と同じグラフ（6条件×8本と N=2000・D=5 の8本）、Θ* も同じ（実験3の値と sparse_meta.json）。
      settings.json の ratio と最終温度のずれ offs、10^8 ステップ、実行シード 100〜163。
hi  : 本計算で上端（Θ*−0.2）が多く選ばれたため、同じグラフ・シードで Θ*+hi_offs（−0.1）を足す（main_geocoolhi_*）。
long: N=2000、D=10・20 の各8本、10^9 ステップ、実行シード 100〜107、settings.json の long_offs の2点。
段数は 100 段（各段 max_steps/100 ステップ）。
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TC = HERE.parent / "tcycle_v1"
sys.path.insert(0, str(TC))
from make_main import META, spec, write  # noqa: E402

STAGES = 100
PRE_THETA = {10: 0.35, 20: 0.80, 40: 1.10}
P8, P9 = 100_000_000, 1_000_000_000


def thetas_star():
    out = {}
    for key, m in json.loads(META.read_text(encoding="utf-8")).items():
        n, d, g = (int(x[1:]) for x in key.split("_")); out[n, d, g] = m["theta_star"]
    for g, m in json.loads((TC / "sparse_meta.json").read_text(encoding="utf-8")).items():
        out[2000, 5, int(g)] = m["theta_star"]
    return out


def main(root, what):
    S = root / "specs"; S.mkdir(parents=True, exist_ok=True); names = []

    def put(name, *a):
        write(S / f"{name}.toml", spec(name, *a)); names.append(name)

    if what == "pre":
        for d, ts in PRE_THETA.items():
            for ratio in (2.5, 5.0, 10.0, 30.0):
                put(f"pre_geocool_r{ratio:g}_d{d}", P8, list(range(32)), [round(ts + o, 2) for o in (-0.3, -0.2, -0.1, 0.0)],
                    [(2000, d, 0)], {"kind": "geocool", "ratio": ratio, "stages": STAGES})
    else:
        s = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
        sm = {"kind": "geocool", "ratio": s["ratio"], "stages": STAGES}
        ts = thetas_star()
        if what in ("main", "hi"):
            offs, tag = (s["offs"], "geocool") if what == "main" else (s["hi_offs"], "geocoolhi")
            for (n, d, g), t in sorted(ts.items(), key=lambda kv: (kv[0][1] != 5, kv[0])):
                put(f"main_{tag}_n{n}_d{d}_g{g}", P8, list(range(100, 164)), [round(t + o, 2) for o in offs], [(n, d, g)], sm)
        else:
            for d in (10, 20):
                for g in range(8):
                    put(f"long_geocool_n2000_d{d}_g{g}", P9, list(range(100, 108)), [round(ts[2000, d, g] + o, 2) for o in s["long_offs"]], [(2000, d, g)], sm)
    print(" ".join(names))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
