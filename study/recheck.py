from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, subprocess, time

p = Path(__file__).resolve().parent


def run(pair):
    part, total = pair
    with (p / f"results/refit_{part}.log").open("w") as f:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(p / "singleton.py"),
                "--all",
                "--parts",
                str(total),
                "--part",
                str(part),
            ],
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=7200,
        )


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with ThreadPoolExecutor(max_workers=total) as q:
        list(q.map(run, [(i, total) for i in range(total)]))
