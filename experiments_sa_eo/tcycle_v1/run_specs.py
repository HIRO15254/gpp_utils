"""gpp-pilot の仕様を順に、低い優先度・限られたスレッド数で流す（続きから再開できる）。

    python run_specs.py <結果の親> <スレッド数> <仕様名>...
"""
import os, subprocess, sys, time
from pathlib import Path

root, threads, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
t0 = time.time()
for name in names:
    subprocess.run([str(root / ("bin/gpp-pilot.exe" if os.name == "nt" else "bin/gpp-pilot")), "run", "--spec", str(root / f"specs/{name}.toml"), "--out",
                    str(root / name), "--threads", threads, "--quiet"], check=True, **({"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}))
    print(f"[{(time.time() - t0) / 60:.1f} min] {name}", flush=True)
