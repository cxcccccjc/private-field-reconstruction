"""Check a rerun case against the archived output, leaving elapsed times aside."""

import argparse
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("rerun", type=Path)
parser.add_argument("case")
args = parser.parse_args()
checks = {}
for category in ["target", "authors"]:
    file = Path(category) / (args.case + ".npz")
    if category == "authors" and not (args.rerun / file).is_file():
        raise SystemExit("Include the full neural comparison in the rerun")
    with (
        np.load(here / file, allow_pickle=False) as ref,
        np.load(args.rerun / file, allow_pickle=False) as new,
    ):
        assert set(new) == set(ref)
        checks[category] = {}
        for k in ref:
            if k.endswith("_time") or k.endswith("_seconds"):
                continue
            x, y = ref[k], new[k]
            if np.issubdtype(x.dtype, np.floating):
                np.testing.assert_allclose(x, y, atol=1e-8, rtol=1e-7)
                checks[category][k] = float(np.max(abs(x - y)))
            else:
                np.testing.assert_array_equal(x, y)
                checks[category][k] = "exact"
print(
    json.dumps(
        dict(
            case=args.case,
            floating_columns="max abs difference",
            timing_fields="excluded",
            checks=checks,
        ),
        indent=2,
    )
)
