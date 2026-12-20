"""Refit PCFR at epsilon 1 and check the three primary fields against saved arrays."""

from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "study"
sys.path.insert(0, str(STUDY))

import context
import signed


def verify(scene):
    public = signed.get(scene, "public")
    cases = signed.get(scene, "primary")
    selected = np.flatnonzero(cases["eps"] == 1)
    d = signed.optimal(1)
    if len(selected) != 100:
        raise ValueError(f"{scene} contains {len(selected)} cases at epsilon 1")
    counts = signed.measure(scene, cases, d, "primary")
    for i in selected[[0, -1]]:
        np.testing.assert_array_equal(counts[i], signed.acquire_d(cases, i, d))
    field, model, auxiliary, _ = context.calibrate(scene, public, cases, d, 1)
    with np.load(STUDY / "results" / f"{scene}_context.npz") as saved:
        for key, estimate in (("field", field), ("model", model), ("aux", auxiliary)):
            np.testing.assert_allclose(estimate, saved[key], atol=1e-10, rtol=1e-10)
        difference = float(np.max(np.abs(field - saved["field"])))
    print(f"{scene}   cases={len(field)}   max_abs_difference={difference:.3g}")


if __name__ == "__main__":
    if not (STUDY / "data" / "primary_metro.npz").is_file():
        raise SystemExit("Run this check in the directory created by prepare.py.")
    for scene in ("metro", "beijing", "occupancy"):
        verify(scene)
