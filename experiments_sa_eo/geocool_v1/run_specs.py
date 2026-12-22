"""gpp-pilot の仕様を順に、低い優先度・限られたスレッド数で流す。

    python run_specs.py <結果の親> <スレッド数> <仕様名>...

gpp-pilot は1実行ごとに results.jsonl へ追記し、再実行すると済んだ実行を飛ばす。
このスクリプトも、止まったら同じコマンドで続きから再開できる。
動いている間は Windows のスリープを止める（プロセスが終わると自動で元に戻る）。
"""
import ctypes, os, subprocess, sys, time
from pathlib import Path

if os.name == "nt":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
root, threads, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
t0 = time.time()
for name in names:
    subprocess.run([str(root / ("bin/gpp-pilot.exe" if os.name == "nt" else "bin/gpp-pilot")), "run", "--spec", str(root / f"specs/{name}.toml"),
                    "--out", str(root / name), "--threads", threads, "--quiet"], check=True,
                   **({"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}))
    print(f"[{(time.time() - t0) / 60:.1f} min] {name}", flush=True)
print("DONE", flush=True)
