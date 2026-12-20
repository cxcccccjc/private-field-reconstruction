"""Exact one-case rerun, including public training and inference."""

from experiment import *
import authors

arg = argparse.ArgumentParser()
arg.add_argument("case")
arg.add_argument("--skip-authors", action="store_true")
args = arg.parse_args()
cfg = check()
jobs = [r for r in cfg["cases"] if r["phase"] == "target"]
i = next(i for i, v in enumerate(jobs) if v["case"] == args.case)
case = jobs[i]
assert not (HERE / "target" / (args.case + ".npz")).exists(), (
    "Run single.py in the clean tree built by rerun.py."
)
train(case["scene"], case["seed"])
run("target", i, len(jobs))
if not args.skip_authors:
    authors.run_authors("target", i, len(jobs))
