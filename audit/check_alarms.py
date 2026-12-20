"""Count detections and false alerts in a prepared run directory."""

import csv
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent.parent


def read(file):
    with (root / "study/results" / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


counts = Counter()
for file in ["alerts_summary.csv", "exact.csv"]:
    for row in read(file):
        if file == "alerts_summary.csv" and row["alarm"] not in ["Point", "Bound"]:
            continue
        for metric in ["tp", "positive", "windows", "bad"]:
            counts[float(row["r"]), row["alarm"], metric] += int(row[metric])
for r in [0, 0.25, 0.5]:

    def cell(method):
        return [counts[r, method, m] for m in ["tp", "positive", "bad", "windows"]]

    assert cell("Bound") == cell("Hoeffding")
    cols = ["Point", "Bound", "Exact", "H-closed", "Closed"]
    assert len({(cell(k)[1], cell(k)[3]) for k in cols}) == 1
    print("Threshold", r)
    for k in cols:
        hits, pos, false, n = cell(k)
        print(
            "%10s  %6d/%d  %8.4f%%    %5d/%d  %8.4f%%"
            % (k, hits, pos, 100 * hits / pos, false, n, 100 * false / n)
        )
    for rule, method, control in [
        ("displayed", "Closed", "Bound"),
        ("both per interval", "Exact", "Bound"),
        ("both propagated", "Closed", "H-closed"),
    ]:
        gain = 100 * (cell(method)[0] - cell(control)[0]) / cell(method)[1]
        print("%19s  %.6f percentage points" % (rule, gain))
    print()
