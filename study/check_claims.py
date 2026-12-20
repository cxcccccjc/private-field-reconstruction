"""Read the execution scores with the Python standard library only.
Compute the primary comparisons directly from the archived scores.
Regenerating client draws and uncertainty intervals requires run_replay.py.
"""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from math import isfinite
from itertools import chain

root = Path(__file__).resolve().parent


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(root / name, "rt", encoding="utf8") as f:
        yield from csv.DictReader(f)


def improvement(pcfr, reference):
    return 100 * (1 - pcfr / reference)


def endpoints():
    sites = ["metro", "beijing", "occupancy"]
    methods = "DMF DMF-V TTDI TTDI-V OSCAR OS-C4 OS-C8 GRR GRR-C GRR-P GRR-X UE UE-X UE-M OUE HR Subset".split()
    tab = defaultdict(dict)
    old = (
        v
        for v in rows("data/published_runs.csv.gz")
        if v["method"] not in ["OSCAR", "OS-C4", "OS-C8"]
    )
    latest = rows("data/refreshed_oscar.csv.gz")
    print(
        "Source, strongest reference, field gain, budget gain, setting gain, matched gain at epsilon 1"
    )
    other = [rows(f"results/{s}_final.csv.gz") for s in sites] + [
        rows(f"results/{s}_pckvue.csv") for s in sites
    ]
    for v in chain(old, latest, *other):
        s, c, a = v["scene"], int(v["cond"]), v["method"]
        if s not in sites or a not in methods + ["field"]:
            continue
        i = int(v["seed"]), int(v["block"])
        assert i not in tab[s, c, a]
        tab[s, c, a][i] = float(v["rmse"]), float(v["mae"])
        assert all(isfinite(z) for z in tab[s, c, a][i])
    for s in sites:
        for c in range(6):
            for a in methods:
                assert tab[s, c, a].keys() == tab[s, c, "field"].keys()
                assert len(tab[s, c, a]) == 100
    assert len(tab) == 3 * 6 * 18

    def mean(s, c, a, z=0):
        return fmean(t[z] for t in tab[s, c, a].values())

    wins = [
        sum(
            mean(s, c, "field", z) < min(mean(s, c, k, z) for k in methods)
            for s in sites
            for c in range(6)
        )
        for z in range(2)
    ]
    assert wins == [14, 16], wins
    for j, s in enumerate(sites):

        def value(a):
            return fmean(mean(s, c, a) for c in range(6))

        best = min(methods, key=value)
        scores = []
        for groups in [[range(6)], [[0, 1, 2, 4, 5], [3]], [[i] for i in range(6)]]:
            peer = sum(min(sum(mean(s, c, a) for c in g) for a in methods) for g in groups) / 6
            scores.append(improvement(value("field"), peer))
        z = defaultdict(list)
        for i in range(12):
            for v in rows(f"results/{s}_independent{i}.csv"):
                if float(v["eps"]) == 1:
                    z[v["method"]].append(float(v["rmse"]))
        assert set(z) == {"field", "UE-W", "UE-M", "unrestricted"}
        assert all(len(v) == 1200 for v in z.values())
        scores.append(
            improvement(fmean(z["field"]), min(fmean(v) for a, v in z.items() if a != "field"))
        )
        print(s, best, " ".join(f"{v:.2f}%" for v in scores))
        assert [round(v, 2) for v in scores] == [
            [6.17, 4.38, 3.0, 2.62],
            [7.76, 7.76, 4.70, 3.62],
            [16.02, 15.95, 10.92, 2.70],
        ][j]
    print("Primary first-place settings for NRMSE and MAE", wins)
    for c, eps, count in [(0, 4, 69208), (3, 1, 20925)]:
        data = [
            v
            for v in rows("results/exact.csv")
            if v["alarm"] == "Closed" and float(v["r"]) == 0 and int(v["cond"]) == c
        ]
        assert all(float(v["eps"]) == eps for v in data)
        tp, eligible = [sum(int(v[k]) for v in data) for k in ["tp", "positive"]]
        assert (tp, eligible) == (count, 108446)
        print("Zero threshold at epsilon", eps, tp, "of", eligible, f"{100 * tp / eligible:.2f}%")
    for s, n, goal in [("kitchen", 20, 0.91), ("oil", 72, 2.92), ("chicago", 18, 0.72)]:
        d = json.loads((root / "delay" / f"{s}.json").read_text())
        splits = d["starts"]
        assert len(splits["target"]) == n
        all_starts = sorted(chain(*splits.values()))
        assert all(b - a >= 24 for a, b in zip(all_starts, all_starts[1:]))
        if s == "chicago":
            assert d["sum_by_split"]["target"] == 507346
        q = defaultdict(dict)
        for v in rows(f"results/{s}_delay.csv"):
            key = (int(v["eps"]), v["method"])
            i = int(v["block"]), int(v["rep"])
            assert i not in q[key]
            q[key][i] = (float(v["rmse"]), float(v["mae"]))
        assert all(len(v) == 8 * n and v.keys() == q[1, "PCFR"].keys() for v in q.values())
        assert q[4, "PCFR"] == q[4, "Subset"]

        def avg(a):
            return fmean(v[0] for v in q[1, a].values())

        gain = improvement(avg("PCFR"), min(avg("Subset"), avg("UE-W")))
        assert round(gain, 2) == goal
        print(
            "Delayed",
            s,
            f"{gain:.2f}%",
            "at epsilon 1,",
            n * 8,
            "paired high-budget executions identical",
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without the optimization flag for numerical checks.")
    endpoints()
