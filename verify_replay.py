"""Optional comparison of the regenerated numerical artifacts before display rounding."""

from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd


def manifest(root):
    entries = (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Changed or corrupted member {name}")
    print(f"Verified {len(entries):,} files against the extraction manifest")


def verify(root):
    archived = root / "released-results"
    new = root / "study/results"
    if not archived.is_dir():
        raise RuntimeError("First run python run_replay.py --regenerate in a fresh extraction")
    stats = []

    def row(label, n, err):
        stats.append((label, n, err))

    for f in sorted(archived.glob("*.csv*")):
        name = f.name
        # Exclude timings and copied evidence, including the optional trip-level experiment.
        if "_delay" in name and not (root / "study/delay/temporary/events.npz").exists():
            continue
        if name.startswith(("singleton_", "oscar_")) or name in {
            "timing.csv",
            "exact_time.csv",
            "trips.csv",
        }:
            continue
        fresh = new / name
        if not fresh.is_file():
            print("Separate diagnostic", name)
            continue
        x, y = (pd.read_csv(j, float_precision="round_trip") for j in (f, fresh))
        pd.testing.assert_frame_equal(x, y, rtol=1e-10, atol=1e-10, obj=name)
        d = (x.select_dtypes(include=np.number) - y.select_dtypes(include=np.number)).abs()
        row(name, len(x), d.fillna(0).to_numpy().max(initial=0.0))
    count = 0
    for f in sorted(archived.glob("*.npz")):
        fresh = new / f.name
        if not fresh.is_file():
            print("Separate diagnostic", f.name)
            continue
        with np.load(f, allow_pickle=False) as x, np.load(fresh, allow_pickle=False) as y:
            assert set(x.files) == set(y.files)
            for k in x.files:
                v, u = x[k], y[k]
                if v.dtype.kind in "biu":
                    np.testing.assert_array_equal(v, u)
                else:
                    np.testing.assert_allclose(v, u, atol=1e-10, rtol=1e-10)
                count += 1
    for field in ["metro", "beijing", "occupancy"]:
        for key in [
            "final.csv.gz",
            "shift.csv",
            "affine.csv",
            "factorial.csv.gz",
            "ablation.csv",
            "pckvue.csv",
            "alarms.csv",
        ] + [f"{k}{i}.csv" for i in range(12) for k in ("independent", "event")]:
            assert any(n == f"{field}_{key}" for n, _, _ in stats), (field, key)
    for key in [
        "condition.csv",
        "overall.csv",
        "gains.csv",
        "pairs.csv",
        "deficit.csv",
        "exact.csv",
        "crossed_ci.csv",
        "rental.csv",
        "refit_local.csv",
        "distinct.csv",
        "same_subset.csv",
        "rivals.csv",
        "bridge_scores.csv",
        "bridge_summary.csv",
        "direction_summary.csv",
        "limit_20.csv",
        "limit_60.csv",
        "sign_limit.csv",
        "delay_lengths.csv",
    ]:
        assert any(n == key for n, _, _ in stats), key
    fields = ["file", "rows", "max_absolute_difference"]
    report = pd.DataFrame(stats, columns=fields)
    report.to_csv(root / "replay_comparison.csv", index=False)
    print(f"Verified {len(stats)} CSV files ({report.rows.sum():,} rows) and {count} arrays")
    print(
        "Maximum absolute numerical difference across checked CSV tables",
        report.max_absolute_difference.max(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", action="store_true", help="Verify a clean extraction before running it"
    )
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    if args.manifest:
        manifest(root)
    else:
        verify(root)
