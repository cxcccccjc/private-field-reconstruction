"""Compare Subset readouts on the very same reports. Check union of reused simulation streams."""

from analysis import *
from ablate import intervention
import context as ct


def run():
    import time

    df = collect()
    vals = []
    summaries = []
    alldata = []
    for s in scenes:

        def low(phase):
            z = get(s, phase)
            return {k: v[z["eps"] == 1] for k, v in z.items()}

        a, x = low("public"), low("primary")
        with intervention("unrestricted"):
            v, model, ridge, log = ct.calibrate(s, a, x, 3, 1)
        d = pd.concat(
            [
                rows(s, x, name, pred)
                for name, pred in [("field", v), ("ridge", ridge), ("model", model)]
            ]
        )
        ref = pd.read_csv(result / f"{s}_ablation.csv").query("method=='unrestricted'")
        np.testing.assert_allclose(
            d.loc[d.method == "field", ["rmse", "mae"]], ref[["rmse", "mae"]], atol=1e-12, rtol=0
        )
        b, _ = bootstrap(d, ["ridge"])
        vals.append(dict(source=s, **b))
        print(s, b, flush=True)
        alldata.append(d)
        if s not in primary:
            continue
        pub = get(s, "public")
        t = get(s, "primary")
        # Derive from original record and channel seeds separately, joined by target case identity.
        rec = np.isin(t["record_seed"], pub["seed"] + 23 * pub["block"] + 101 * pub["cond"])
        enc = np.isin(t["codec_seed"], pub["seed"] + 41 * pub["block"] + 301 * pub["cond"])
        both = rec & enc
        keep = ~(rec | enc)
        q = pd.DataFrame({k: v[keep] for k, v in t.items() if k in ["block", "seed", "cond"]})
        assert not q.duplicated().any()
        y = df[df.scene == s].merge(q, on=["block", "seed", "cond"])
        h = y.groupby(["block", "cond", "method"]).rmse.mean().reset_index()
        assert h.groupby("method").size().eq(120).all()
        g, _ = bootstrap(h, lit)
        print(s, "hist", rec.sum(), enc.sum(), both.sum(), keep.sum(), g, flush=True)
        summaries.append(
            dict(
                scene=s, records=rec.sum(), encoder=enc.sum(), both=both.sum(), kept=keep.sum(), **g
            )
        )
    pd.concat(alldata).to_csv(result / "same_subset.csv", index=False)
    pd.DataFrame(vals).to_csv(result / "same_subset_pairs.csv", index=False)
    pd.DataFrame(summaries).to_csv(result / "seed_union.csv", index=False)


if __name__ == "__main__":
    run()
