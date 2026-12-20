"""Launch independent one-thread CPU workers with stage logs."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("mode")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--script", default="experiment.py")
p.add_argument("--timeout", type=int, default=3300)
a = p.parse_args()
logs = HERE / "logs"
logs.mkdir(exist_ok=True)
jobs = []
start = time.perf_counter()
for n in range(a.workers):
    logfile = logs / f"{Path(a.script).stem}_{a.mode}_{n}.log"
    with logfile.open("a", encoding="utf8") as f:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(HERE / a.script),
                a.mode,
                "--chunk",
                str(n),
                "--chunks",
                str(a.workers),
            ],
            cwd=HERE,
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    jobs.append((proc, logfile))
while any(proc.poll() is None for proc, _ in jobs):
    time.sleep(2)
    if time.perf_counter() - start > a.timeout:
        for proc, _ in jobs:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in jobs:
            proc.wait()
        raise TimeoutError(a.mode)
for proc, path in jobs:
    if proc.returncode:
        print(path.read_text(encoding="utf8")[-1700:])
        raise SystemExit(proc.returncode)
print(
    a.mode,
    "completed",
    len(jobs),
    "workers in",
    round(time.perf_counter() - start, 2),
    "s",
    flush=True,
)
