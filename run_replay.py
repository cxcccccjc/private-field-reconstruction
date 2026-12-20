"""Recompute PCFR metrics and verify the reference tables in a prepared run directory."""

from pathlib import Path
import json, sys, hashlib, os, subprocess, shutil
from argparse import ArgumentParser

root = Path(__file__).resolve().parent
scenes = "metro beijing occupancy jena power ett".split()
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONUTF8="1",
)


def run(script, *args):
    f = root / script
    print("Running", f.name, " ".join(args), flush=True)
    subprocess.run([sys.executable, str(f), *args], cwd=f.parent, check=True)


def study(f, *args):
    run("study/" + f + ".py", *args)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "--regenerate",
        action="store_true",
        help="Redraw latent events, generate fresh reports and refit low-budget estimators in a new working directory.",
    )
    ap.add_argument(
        "--classic",
        type=int,
        help="Also re-fit all 1,800 original primary comparisons from stored neural weights, with this many workers.",
    )
    ap.add_argument(
        "--sample",
        action="store_true",
        help="Check 18 cases from original weights, covering all settings.",
    )
    ap.add_argument(
        "--adapters",
        choices=["sample", "nonneural", "all", "one"],
        help="Refit the original literature settings from stored public selections.",
    )
    ap.add_argument(
        "--jobs", type=int, default=4, help="Workers for the legacy adapters or trip-level rerun."
    )
    ap.add_argument(
        "--delayed",
        action="store_true",
        help="Retrieve public series and trips, repeat training and refit the delayed-reference experiment.",
    )
    ap.add_argument(
        "--trips",
        action="store_true",
        help="Download the operator data to memory and reconstruct the trip-level sample locally.",
    )
    ap.add_argument(
        "--oscar",
        choices=["cpu", "cuda"],
        help="Fit the three current OSCAR settings with site-specific randomness.",
    )
    opts = ap.parse_args()
    if not __debug__:
        ap.error("Run without Python optimization to enable the checks.")
    if not (root / "study/delay/launch.json").is_file():
        ap.error("First use prepare.py to create a run directory, then run this script there.")
    from source_checks import check_registered

    assert opts.jobs >= 1
    for k, h in json.loads((root / "study/delay/launch.json").read_text())["code"].items():
        check_registered(root / "study" / k, h)
    for label in ["factorial", "trips", "event", "affine", "deficit", "pair", "limit"]:
        plan = (
            "trips_plan"
            if label == "trips"
            else "event_scope"
            if label == "event"
            else label + "_plan"
            if label in ["affine", "deficit", "pair", "limit"]
            else label
        )
        assert (
            hashlib.sha256((root / "study" / f"{plan}.md").read_bytes()).hexdigest().upper()
            == (root / "study" / f"{label}_lock.txt").read_text().strip()
        )
    for line in (root / "study/frozen.sha256").read_text().splitlines():
        sha, path = line.split()
        check_registered(root / "study" / path, sha)
    assert (
        hashlib.sha256((root / "study/rental.md").read_bytes()).hexdigest().upper()
        == (root / "study/bike/lock.txt").read_text().strip()
    )
    # Keep the untouched archive for the checksums. Use a fresh extraction when repeating.
    if not (root / "extra/target").is_dir():
        run("extra/restore.py")
    if (
        opts.regenerate
        or opts.sample
        or opts.classic
        or opts.adapters
        or opts.trips
        or opts.oscar
        or opts.delayed
    ):
        run("external/fetch_authors.py")
        v = Path(
            "outputs/manuscript_20261012/primary_artifact/project/work/upgrade/vendor/Time-DMF/model_package/Mamba.py"
        )
        vendor = v.parents[2]
        shutil.copytree(
            root / "external/engine" / vendor, root / "study/single" / vendor, dirs_exist_ok=True
        )
    if opts.regenerate:
        run("external/audit.py")
        run("extra/audit.py")
        st = root / "study"
        saved = root / "released-results"
        if saved.exists():
            raise RuntimeError("Choose a fresh extraction for --regenerate.")
        (st / "results").rename(saved)
        (st / "results").mkdir()
        for f in saved.glob("singleton_14_*.csv"):
            shutil.copyfile(f, st / "results" / f.name)
        study("channels", *scenes)
        study("context", *scenes)
        study("field", *scenes)
        study("ablate", *scenes)
        study("certify", *scenes)
        study("exact")
        study("shift")
        study("rental", "eval")
        study("rental_controls", "jobs")
        study("joint_control")
        study("ue_pair")
        study("independent")
        study("event_fit")
        study("affine")
        study("deficit")
        study("factorial")
        study("pair_test")
        study("limit_test")
        study("same_reports")
        if not opts.trips:
            for f in ["trips.csv", "trips.json"]:
                shutil.copyfile(saved / f, st / "results" / f)
        if not opts.delayed:
            for f in saved.glob("*_delay*.csv"):
                shutil.copyfile(f, st / "results" / f.name)
    if opts.delayed:
        study("delay_data")
        study("delay")
    if opts.trips:
        study("trip_sensor", "prep")
        study("trip_sensor", "jobs", str(opts.jobs))
    if opts.oscar:
        study(
            "oscar_refresh", "--jobs", str(opts.jobs), *(["--cuda"] if opts.oscar == "cuda" else [])
        )
    if opts.adapters:
        task = opts.adapters
        workers = 1 if task == "one" else min(opts.jobs, 18 if task == "sample" else 1800)
        study(
            "replay_prior",
            "--method",
            "classical" if task == "nonneural" else "all",
            "--workers",
            str(workers),
            *(["--full"] if task in ["nonneural", "all"] else ["--one"] if task == "one" else []),
        )
    if opts.classic:
        study("recheck", str(opts.classic))
    if opts.sample:
        study("singleton")
    study("analysis")
    study("rivals")
    study("delay_summary")
    study("bound")
    study("check")
    study("tables")
    study("supp_tables")
    study("precision")
    study("factorial", "summary")
    study("extra_tables")
    study("crossed")
    study("excursion_table")
    study("distinct")
    study("e_tables")
    study("local_refit")
    study("pathways")
    study("sign_limit")
    study("pair_summary")
    study("rental_table")
    from layout_tables import convert

    raw = root / "paper/tab_unformatted"
    raw.mkdir(exist_ok=True)
    for f in sorted((root / "expected").glob("*.tex")):
        shutil.copyfile(root / "paper/tab" / f.name, raw / f.name)
    assert convert(raw, root / "paper/tab") == 28
    for f in sorted((root / "expected").glob("*.tex")):
        x = (root / "paper/tab" / f.name).read_text().strip()
        assert f.read_text().strip() == x, f.name
    print("Verified 28 generated tables against the reference files.")
