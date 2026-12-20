"""Create an isolated run from the frozen data and code. No result is overwritten."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXTRA = (HERE / "ETT-LICENSE").exists()
arg = argparse.ArgumentParser()
arg.add_argument("output", type=Path)
arg.add_argument("--workers", type=int, default=4)
arg.add_argument(
    "--single", help="One exact target id from manifest.csv, for example power_401_0_1"
)
arg.add_argument("--skip-authors", action="store_true")
args = arg.parse_args()
if not 1 <= args.workers <= 32:
    raise ValueError("Use 1 to 32 workers")
dest = args.output.resolve()
if dest.exists():
    raise SystemExit("Use a new destination for the independent run")
dest.mkdir(parents=True)
for src in [HERE / "engine", HERE / "data"]:
    shutil.copytree(src, dest / src.name)
for path in HERE.glob("*.py"):
    shutil.copy2(path, dest / path.name)
for fn in [
    "contract.json",
    "authors_contract.json",
    "manifest.csv",
    "neural_source.json",
    "pinned_authors.json",
    "requirements.txt",
]:
    shutil.copy2(HERE / fn, dest / fn)
if EXTRA:
    (dest / "raw").mkdir()
    shutil.copy2(HERE / "raw/ETTm1.csv", dest / "raw/ETTm1.csv")
    shutil.copy2(HERE / "ETT-LICENSE", dest / "ETT-LICENSE")


def invoke(*cmd):
    subprocess.run([sys.executable, "-B", *cmd], cwd=dest, check=True)


invoke("fetch_authors.py")
if EXTRA:
    invoke(
        "-c",
        "from prepare import prepare,DATA; from restore import original_zip_metadata; prepare(); original_zip_metadata(DATA / 'ett.npz')",
    )
if args.single:
    invoke("single.py", args.single, *(["--skip-authors"] if args.skip_authors else []))
else:
    for stage in ("train", "public", "target"):
        invoke("parallel.py", stage, "--workers", str(args.workers), "--timeout", "7200")
    if not args.skip_authors:
        invoke(
            "parallel.py",
            "target",
            "--workers",
            str(args.workers),
            "--script",
            "authors.py",
            "--timeout",
            "14400",
        )
    invoke("audit.py", *(["--core-only"] if args.skip_authors else []))
print("Complete", dest)
