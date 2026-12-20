"""Secondary comparison with one Subset reference for all increments."""

from rivals import *
from pair_test import verify_pair
import context as ct
from tables import tab, names
from delay_data import sites


def calculate():
    high = pd.read_csv(result / "refit_local.csv")
    low = pd.read_csv(result / "same_subset.csv")
    cols = ["seed", "block", "cond"]
    logs = []
    data = []
    for s in primary:
        a, x = get(s, "public"), get(s, "primary")
        _, _, aux, _ = ct.calibrate(s, a, x, 1, 4)
        aa = rows(s, {k: v[x["eps"] == 4] for k, v in x.items()}, "ridge", aux)
        live = pd.read_csv(result / (s + "_final.csv.gz"))
        # Pair the public temporal branch and its own forward estimate at both budgets.
        lo = low[low.scene == s]
        A = pd.concat([lo[lo.method == "ridge"], aa])
        B = pd.concat([lo[lo.method == "field"], high[high.scene == s]])
        D = live[live.method == "field"]
        C = pd.concat([D[D.eps == 1], high[high.scene == s]])
        wide = pd.DataFrame({k: v.set_index(cols).rmse for k, v in zip("ABCD", (A, B, C, D))})
        keep = pd.read_csv(result / f"{s}_retained.csv").set_index(cols).distinct
        wide["retained"] = keep
        assert wide.shape == (600, 5) and not wide.isna().any().any() and wide.retained.sum() == 397
        assert (
            wide[wide.index.get_level_values("cond") != 3].B
            == wide[wide.index.get_level_values("cond") != 3].C
        ).all()
        data.append(wide.reset_index().assign(scene=s))
        for t, f in [("all", wide), ("retained", wide[wide.retained])]:
            a = f.groupby(["block", "cond"])[list("ABCD")].mean()
            assert len(a) == 120
            Y = a.groupby("block").mean().to_numpy()
            raw = Y.mean(0)
            A, B, C, D = raw
            x = np.vstack([np.full((1, 20), 0.05), resample(20)]) @ Y
            r = dict(scene=s, subset=t, **dict(zip("ABCD", raw)))
            for i, j, key in [
                (0, 1, "forward"),
                (1, 2, "channel"),
                (2, 3, "decoder"),
                (0, 3, "total"),
                (1, 3, "both"),
                (1, 2, "both_local"),
            ]:
                gain = 100 * (x[:, i] - x[:, j]) / x[:, i if key in ["both", "both_local"] else 0]
                r[key] = gain[0]
                r[key + "_lo"], r[key + "_hi"] = np.quantile(gain[1:], [0.025, 0.975])
            assert abs(r["total"] - sum(r[k] for k in ["forward", "channel", "decoder"])) < 1e-10
            logs.append(r)
    pd.concat(data).to_csv(result / "bridge_scores.csv", index=False)
    q = pd.DataFrame(logs)
    q.to_csv(result / "bridge_summary.csv", index=False)
    print(
        q[
            [
                "scene",
                "subset",
                "A",
                "B",
                "C",
                "D",
                "forward",
                "channel",
                "decoder",
                "total",
                "both",
                "both_lo",
                "both_hi",
                "both_local",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    return q


def lengths():
    rows2 = []
    for s in sites:
        df = pd.read_csv(result / f"{s}_delay.csv")
        d = df[df.eps == 1].pivot_table(index="block", columns="method", values="rmse")
        for k in [1, 2, 4]:
            a = resample(len(d), k) @ d[["PCFR", "UE-W", "Subset"]].to_numpy()
            q = 100 * (1 - a[:, 0] / a[:, 1:].min(1))
            lo, hi = np.quantile(q, [0.025, 0.975])
            rows2.append(dict(scene=s, length=k, lo=lo, hi=hi))
    z = pd.DataFrame(rows2)
    z.to_csv(result / "delay_lengths.csv", index=False)
    print(z.round(3).to_string(index=False))


if __name__ == "__main__":
    verify_pair()
    calculate()
    lengths()
