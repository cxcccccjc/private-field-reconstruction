"""Seed-only filters for sensitivity analysis. The keep masks use no measured values or scores."""

from analysis import *
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix


def plan(pub, t):
    pr = pub["seed"] + 23 * pub["block"] + 101 * pub["cond"]
    pg = pub["seed"] + 41 * pub["block"] + 301 * pub["cond"] + 321
    rr, gg = t["record_seed"], t["codec_seed"] + 321
    a = np.stack([rr, gg], 1).astype(int)
    public = set(map(int, np.r_[pr, pg]))
    ok = np.all(~np.isin(a, list(public)), 1)
    assert ok.sum() == 528
    # Select distinct integer initializers within source across both roles.
    pairs = a[ok]
    y = t["block"][ok] * 6 + t["cond"][ok]
    assert len(np.unique(y)) == 120
    assert np.all(pairs[:, 0] != pairs[:, 1])
    q, inv = np.unique(pairs.ravel(), return_inverse=True)
    k = len(pairs)
    row = np.r_[inv.ravel(), len(q) + y]
    col = np.r_[np.repeat(np.arange(k), 2), np.arange(k)]
    H = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(q) + 120, k)).tocsr()
    lo = np.r_[np.zeros(len(q)), np.ones(120)]
    hi = np.r_[np.ones(len(q)), np.full(120, 5)]
    cost = -1 - np.random.default_rng(240083).uniform(0, 1e-4, k)
    ans = milp(
        cost,
        integrality=np.ones(k),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(H, lo, hi),
        options={"mip_rel_gap": 0.0},
    )
    assert ans.success
    keep = ok.copy()
    keep[ok] = ans.x > 0.5
    assert len(set(a[keep].ravel())) == keep.sum() * 2
    return ok, keep


def test():
    filters = {s: plan(get(s, "public"), get(s, "primary")) for s in primary}
    log = []
    df = collect()
    for s in primary:
        t = get(s, "primary")
        L = pd.DataFrame({k: t[k] for k in ["block", "cond", "seed", "record_seed", "codec_seed"]})
        for label, ix in zip(["cross", "distinct"], filters[s]):
            L[label] = ix
            y = df[df.scene == s].merge(
                L.loc[ix, ["block", "seed", "cond"]], on=["block", "seed", "cond"]
            )
            h = y.groupby(["block", "cond", "method"]).rmse.mean().reset_index()
            assert h.groupby("method").size().eq(120).all()
            g, _ = bootstrap(h, lit)
            log.append(dict(scene=s, keep=int(ix.sum()), selection=label, **g))
        L.to_csv(result / f"{s}_retained.csv", index=False)
    z = pd.DataFrame(log)
    print(z.to_string(index=False))
    z.to_csv(result / "distinct.csv", index=False)


if __name__ == "__main__":
    test()
