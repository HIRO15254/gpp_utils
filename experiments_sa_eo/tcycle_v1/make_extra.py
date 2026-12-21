"""追加実験の仕様。実行時の都合で本計算の後に流す。

    python make_extra.py <結果の親> long|scan5|sparse

long  : N=2000 D=10・20 のグラフ8本、10^9 ステップ、実行シード 100〜107、定温SA・徐冷・サーマルサイクリング（加熱の長さは 10^7 で、サイクル数を10^8 と同じにする）
scan5 : N=2000 D=5 のグラフ8本、10^8、定温SA を7温度×実行シード 0〜15（Θ* と平滑化Dの g を決める）
sparse: D=5 の本計算。実験3と同じ形（Θ*基準、実行シード 100〜163）
"""
import json, statistics as st, sys
from make_main import META, SETTINGS, spec
from pathlib import Path

root, what = Path(sys.argv[1]), sys.argv[2]
S = root / "specs"
P8, P9 = 100_000_000, 1_000_000_000
names = []


def put(name, *a):
    (S / f"{name}.toml").write_text(spec(name, *a), encoding="utf-8", newline="\n"); names.append(name)


if what == "long":
    meta = json.loads(META.read_text(encoding="utf-8"))
    for d in (10, 20):
        for g in range(8):
            ts = meta[f"n2000_d{d}_g{g}"]["theta_star"]
            for m, offs, sm in (("cool", (-0.3, -0.2), SETTINGS["cool"]["smoother"]), ("none", (-0.05, 0.0), {"kind": "none"}),
                                ("tcycle", (0.1, 0.2), {"kind": "tcycle", "len": 10_000_000, "decay": True})):
                put(f"long_{m}_n2000_d{d}_g{g}", P9, list(range(100, 108)), [round(ts + o, 2) for o in offs], [(2000, d, g)], sm)
elif what == "scan5":
    put("scan5_none_n2000_d5", P8, list(range(16)), [-0.25, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05], [(2000, 5, g) for g in range(8)], {"kind": "none"})
else:
    t = {}
    for line in open(root / "scan5_none_n2000_d5/results.jsonl", encoding="utf-8"):
        r = json.loads(line); t.setdefault((r["graph"]["seed"], round(r["theta"], 2)), []).append((r["basin_best"][-1], r["f_cur"][-1] - r["f_best"][-1]))
    out = {}
    for g in range(8):
        ts = min((k[1] for k in t if k[0] == g), key=lambda x: st.mean(v[0] for v in t[g, x]))
        gap = st.mean(v[1] for v in t[g, ts]); out[g] = dict(theta_star=ts, gap_mean=gap, stun_g=0.07 / gap)
        for m, offs, sm in (("none", (-0.1, -0.05, 0, 0.05, 0.1), {"kind": "none"}), ("stun", (-0.1, -0.05, 0, 0.05, 0.1), {"kind": "stun", "g": 0.07 / gap}),
                            *((k, v["offs"], v["smoother"]) for k, v in SETTINGS.items())):
            put(f"sparse_{m}_n2000_d5_g{g}", P8, list(range(100, 164)), [round(ts + o, 2) for o in offs], [(2000, 5, g)], sm)
    Path(__file__).with_name("sparse_meta.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(" ".join(names))
