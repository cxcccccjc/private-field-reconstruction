from field import *

families = {
    "TIME-DMF": ["DMF", "DMF-V"],
    "TTDI": ["TTDI", "TTDI-V"],
    "OSCAR": ["OSCAR", "OS-C4", "OS-C8"],
    "PCKV-GRR": ["GRR", "GRR-C", "GRR-P", "GRR-X"],
    "PCKV-UE": ["UE", "UE-X", "UE-M"],
    "OUE": ["OUE"],
    "HR": ["HR"],
    "Subset": ["Subset"],
}
lit = sum(families.values(), [])
newlit = ["TIME-DMF", "TTDI", "HR", "OUE", "Subset", "UE-M"]
fields = ["rmse", "mae", "shape", "diff", "q95", "mse"]


def comparison_scores():
    y = pd.read_csv(data / "published_runs.csv.gz")
    z = pd.read_csv(data / "refreshed_oscar.csv.gz")
    keys = ["scene", "seed", "block", "cond", "method", "eps", "start"]
    ix = y.method.isin(families["OSCAR"])
    assert ix.sum() == len(z) == 5400
    u = y.loc[ix, keys].merge(z, on=keys, validate="1:1", how="left", sort=False)
    assert u[["rmse", "mae"]].notna().all().all()
    y.loc[ix, ["rmse", "mae"]] = u[["rmse", "mae"]].to_numpy()
    return y


def collect():
    d = pd.concat(
        [pd.read_csv(result / f"{s}_final.csv.gz") for s in scenes]
        + [pd.read_csv(result / f"{s}_pckvue.csv").query("method=='UE-M'") for s in scenes]
        + [comparison_scores()]
    )
    assert not d.duplicated(["scene", "seed", "cond", "block", "method"]).any()
    assert np.isfinite(d[["rmse", "mae"]]).all().all()
    for s in scenes:
        a = d[d.scene == s]
        assert a.groupby(["cond", "method"]).size().eq(100 if s in primary else 64).all()
        assert a.groupby("method").size().eq(600 if s in primary else 128).all()
    return d


def bootstrap(y, peers, length=2, B=20000):
    # All repeats and conditions of one block stay together. Resample the complete method vector.
    P = peers + ["field"]
    Y = y.pivot_table(index="block", columns="method", values="rmse")[P].to_numpy()
    n = len(Y)
    assert np.isfinite(Y).all()
    rng = np.random.default_rng(50112 + length)
    I = (rng.integers(n, size=(B, int(np.ceil(n / length)), 1)) + np.arange(length)) % n
    freq = np.eye(n)[I.reshape(B, -1)[:, :n]].mean(1)
    avg = freq @ Y
    truth = Y.mean(0)
    delta = truth[:-1] - truth[-1]
    diffs = avg[:, :-1] - avg[:, [-1]]
    # Re-select comparison endpoint inside each bootstrap and compute simultaneous bands.
    best0 = truth[:-1].min()
    gain = 1 - truth[-1] / best0
    gains = 1 - avg[:, -1] / avg[:, :-1].min(1)
    sd = diffs.std(0, ddof=1)
    critical = np.quantile(np.abs((diffs - delta) / np.maximum(sd, 1e-10)).max(1), 0.95)
    vals = np.quantile(diffs, [0.025, 0.975], axis=0)
    panel = pd.DataFrame(
        dict(
            method=peers,
            delta=delta,
            lo=vals[0],
            hi=vals[1],
            simlo=delta - critical * sd,
            simhi=delta + critical * sd,
        )
    )
    return dict(
        best=P[int(truth[:-1].argmin())],
        best_rmse=best0,
        rmse=truth[-1],
        gain=100 * gain,
        lo=100 * np.quantile(gains, 0.025),
        hi=100 * np.quantile(gains, 0.975),
        sim=panel.simlo.min(),
    ), panel


def summarize():
    df = collect()
    cond = df.groupby(["scene", "cond", "method"])[fields].mean()
    cond.to_csv(result / "condition.csv")
    table = df.groupby(["scene", "method"])[fields].mean()
    table.to_csv(result / "overall.csv")
    groups = []
    sim = []
    for s in scenes:
        v = table.loc[s]
        pool = lit if s in primary else newlit
        a = df[df.scene == s]
        for c in [-1] + list(sorted(set(a.cond))):
            y = a if c < 0 else a[a.cond == c]
            for g, q in [
                ("published", pool),
                (
                    "controls",
                    [
                        "model",
                        "aux",
                        "equal",
                        "GLS",
                        "Scalar-D10",
                        "our",
                        "GRR ridge",
                        "mu",
                        "Persistence",
                    ],
                ),
            ]:
                for l in [1, 2, 4] if c in (-1, 3) else [2]:
                    overall, panel = bootstrap(y, q, l)
                    groups.append(dict(scene=s, cond=c, group=g, length=l, **overall))
                    sim.append(panel.assign(scene=s, cond=c, group=g, length=l))
        print(s, v.loc[pool + ["field"]][["rmse", "mae"]].sort_values("rmse").head(6).round(5))
    f = pd.DataFrame(groups)
    f.to_csv(result / "gains.csv", index=False)
    pd.concat(sim).to_csv(result / "pairs.csv", index=False)
    print(
        f.query('length==2 and group=="published" and (cond==-1 or cond==3)')
        .round(5)
        .to_string(index=False)
    )
    print(
        f.query('length==2 and group=="published" and cond>=0 and scene in @primary')
        .groupby("scene")
        .gain.apply(lambda x: sum(x > 0))
    )
    alarms = pd.concat([pd.read_csv(result / f"{s}_alarms.csv") for s in scenes])
    ar = (
        alarms[alarms.scene.isin(primary)]
        .groupby(["r", "alarm"])[["windows", "questions", "positive", "tp", "fp", "called", "bad"]]
        .sum()
    )
    ar.to_csv(result / "alerts_summary.csv")
    print(ar)


if __name__ == "__main__":
    summarize()
