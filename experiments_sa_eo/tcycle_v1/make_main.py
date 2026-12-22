"""本計算の仕様を作る。実験3（smoothing_neighbor_v1）と同じグラフ・実行シード・ステップ数で、
グラフごとの Θ*（実験3の予備走査の値）を基準にした5温度を流す。

    python make_main.py <仕様の出力先>

設定は choose_prescan.py の結果で選ぶ。SETTINGS の offs は Θ* からのずれ。
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
META = HERE.parent / "smoothing_neighbor_v1" / "agg" / "scan_meta.json"
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))


def spec(note, steps, seeds, thetas, graphs, smoother):
    lines = [f"# {note}", "alpha = 0.05", f"max_steps = {steps}", f"run_seeds = {seeds}", 'neighborhoods = ["flip"]', f"thetas = {thetas}", ""]
    for n, d, g in graphs:
        lines += ["[[graphs]]", 'kind = "geometric"', f"node_count = {n}", f"expected_degree = {float(d)}", f"seed = {g}", ""]
    return "\n".join(lines + ["[[smoothers]]"] + [f"{k} = {json.dumps(v)}" for k, v in smoother.items()]) + "\n"


def write(path, text):
    """UTF-8・LF で書く（インスタンスの Python 3.9 でも動くように open を使う）。"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    out = Path(sys.argv[1])
    for name, s in SETTINGS.items():
        for key, m in json.loads(META.read_text(encoding="utf-8")).items():
            n, d, g = (int(x[1:]) for x in key.split("_"))
            th = [round(m["theta_star"] + o, 2) for o in s["offs"]]
            write(out / f"main_{name}_{key}.toml", spec(f"tcycle v1 main {name}", 100_000_000, list(range(100, 164)), th, [(n, d, g)], s["smoother"]))


if __name__ == "__main__":
    main()
