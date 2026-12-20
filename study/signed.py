"""Distinct-key signed subsets with a public, two-estimator inverse."""

from experiment import *
from channels import grid, edges, draw_records, ridge, apply, grid_reg
from scipy.special import betainc
from scipy.stats import beta
from itertools import combinations, product
from functools import lru_cache
import time

K = 5


def gains(d, e):
    v = np.expm1(e)
    b = d * v / (2 * K + d * v)
    a = b * (K - d) / (K - 1)
    return a, b


def risk(d, e, w=0.25):
    a, b = gains(d, e)
    return d / b**2 + w * d * (1 - d / K) / a**2


def optimal(e):
    return min(range(1, K), key=lambda d: risk(d, e))


@lru_cache(None)
def matrix(d, e):
    Z = []
    for S in combinations(range(K), d):
        for signs in product(range(2), repeat=d):
            entry = np.zeros((K, 2), int)
            entry[list(S), signs] = 1
            Z.append(entry.ravel())
    Z = np.array(Z)
    P = 1 + np.expm1(e) * Z.T
    P /= P.sum(-1, keepdims=True)
    assert np.isclose((P.max(0) / P.min(0)).max(), np.exp(e))
    a, b = gains(d, e)
    m = P @ Z
    t = np.eye(10).reshape(10, 5, 2)
    np.testing.assert_allclose(m[:, ::2] - m[:, 1::2], b * (t[:, :, 0] - t[:, :, 1]), atol=1e-12)
    np.testing.assert_allclose(m[:, ::2] + m[:, 1::2], (d - a) / K + a * t.sum(-1), atol=1e-12)
    return Z, P


def acquire_d(x, i, d):
    e = float(x["eps"][i])
    n = int(x["ng"][i].sum())
    c = int(x["cond"][i])
    seed = int(x["seed"][i])
    block = int(x["block"][i])
    rs = int(x["record_seed"][i]) if "record_seed" in x else seed + block * 23 + c * 101
    cs = int(x["codec_seed"][i]) if "codec_seed" in x else seed + block * 41 + c * 301
    events = draw_records(x["truth"][i], rs, n, 0.2 if c == 4 else 0.6, 0.05 if c == 5 else 0.0)
    grouping = np.random.default_rng(cs + 321)
    rng = np.random.default_rng(np.random.SeedSequence([cs, rs, 3053, d]))
    Z, P = matrix(d, e)
    out = np.zeros_like(x["counts"][i], dtype=int)
    for a, t in np.ndindex(out.shape[:2]):
        for j, ix in enumerate(np.split(grouping.permutation(n), 2)):
            v = events["u"][a, t, ix]
            use = events["A"][a, t, ix]
            bad = events["bad"][a, ix]
            k = np.where(use, np.searchsorted(edges[j, 1:-1], v, side="right"), 4)
            r = (
                np.clip(
                    (events["y"][a, t, ix] - np.interp(v, grid, x["mu"][i, a, t]))
                    / x["rad"][i, a, t, j],
                    -1,
                    1,
                )
                * use
            )
            tau = 2 * k + (grouping.random(len(ix)) >= (1 + r) / 2)
            grouping.random(len(ix))
            grouping.integers(0, 10, len(ix))
            clean = np.bincount(tau[~bad], minlength=10)
            h = rng.multinomial(clean, P).sum(0)
            if bad.any():
                h[np.argmax(Z[:, 6] - Z[:, 7])] += bad.sum()
            out[a, t, j] = h @ Z
    assert np.all(out.sum(-1) == d * x["ng"][i])
    return out


def measure(s, x, d, phase):
    if d == 1:
        return x["counts"].astype(int)
    f = result / f"{s}_d{d}_{phase}.npz"
    ix = np.where(x["eps"] == 1)[0]
    full = x["counts"].astype(int)
    if f.exists():
        a = np.load(f)
        assert (
            np.array_equal(a["i"], ix)
            and np.array_equal(x["block"][ix], a["block"])
            and np.array_equal(x["seed"][ix], a["seed"])
        )
        full[ix] = a["counts"]
    else:
        for i in ix:
            full[i] = acquire_d(x, i, d)
        np.savez_compressed(
            f, counts=full[ix].astype("int16"), i=ix, seed=x["seed"][ix], block=x["block"][ix]
        )
    return full


# Exact beta masses, point quadrature for clipped public training responses only.
Tg = np.stack(
    [
        np.diff(betainc(np.arange(1, 5)[None, :], np.arange(4, 0, -1)[None, :], z[:, None]), axis=0)
        for z in edges
    ]
)


def quadrature():
    x, w = np.polynomial.legendre.leggauss(6)
    cuts = np.unique(np.r_[grid, edges.flatten()])
    delta = np.diff(cuts)[:, None] / 2
    u = (cuts[:-1, None] + delta * (1 + x)).ravel()
    W = (delta * w).ravel()
    B = beta.pdf(u[:, None], np.arange(1, 5), np.arange(4, 0, -1))
    C = np.array([np.eye(4)[np.searchsorted(z[1:-1], u, side="right")] for z in edges])
    return np.array([np.interp(u, grid, z) for z in np.eye(8)]), np.einsum(
        "u,uj,guk->gkju", W, B, C
    )


ip, quad = quadrature()


def clock(h, d, e):
    a, b = gains(d, e)
    A = np.zeros((2, 5, 5))
    A[:, :4, :4] = Tg
    A[:, 4, 4] = 1
    A = (a * A + (d - a) / K) / d
    f = h / (h.sum(-1, keepdims=True))
    W = np.ones_like(f) / 5
    for i in range(75):
        z = np.einsum("igj,gkj->igk", W, A)
        W *= np.einsum("igk,gkj->igj", f / z, A)
        W = np.maximum(W, 1e-7)
        W /= W.sum(-1, keepdims=True)
    return W[:, :, :4]


def forward(h, R, mu, errors, d, e):
    # Shape (site,window,view,key,sign), errors (replay,site,window,node)
    a, b = gains(d, e)
    h = h.reshape(-1, 2, 5, 2).astype(float)
    sizes = h.sum((2, 3)) / d
    freq = h / sizes[:, :, None, None]
    w = clock(h.sum(-1), d, e)
    mass = np.einsum("gkj,igj->igk", Tg, w)
    pr = (d - a) / K + a * mass
    obs = (freq[:, :, :4, 0] - freq[:, :, :4, 1]).reshape(len(w), 8) / b
    # Reuse all eight public horizons at the same site, in local radius units.
    out = np.empty_like(mu)
    for c in range(len(mu)):
        L = errors[:, c].reshape(-1, 8)
        for t in range(8):
            k = c * 8 + t
            V = L / R[c, t]
            outcome = (V @ ip).clip(-1, 1)
            H = np.einsum("gj,gkju->gku", w[k], quad)
            D = outcome @ H.reshape(8, -1).T
            z = D.mean(0)
            center = V.mean(0)
            U = V - center
            J = D - z
            cov = J.T @ J / len(J)
            cross = U.T @ J / len(J)
            # Exact average conditional covariance, heterogeneous histories as prior.
            for g in range(2):
                ix = slice(4 * g, 4 * g + 4)
                M = D[:, ix]
                cov[ix, ix] += (np.diag(pr[k, g]) / b**2 - M.T @ M / len(M)) / sizes[k, g]
            est = center + cross @ np.linalg.solve(cov + np.eye(8) * 1e-12, obs[k] - z)
            out[c, t] = mu[c, t] + R[c, t] * est
    return out, obs.reshape(mu.shape)


def joint(s, a, x, d):
    pred = x["our"].copy()
    models = []
    Q = []
    pout = []
    for phase, y in [("public", a), ("primary", x)]:
        cs = measure(s, y, d, phase)
        ix = y["eps"] == 1
        m, z = zip(
            *(
                forward(cs[i], y["rad"][i, :, :, 0], y["mu"][i], y["errors"][i], d, 1.0)
                for i in np.where(ix)[0]
            )
        )
        lo, hi = scale(s, y)
        models.append(
            np.clip(
                m, np.broadcast_to(lo, y["mu"].shape)[ix], np.broadcast_to(hi, y["mu"].shape)[ix]
            )
        )
        Q.append(np.stack(z))
    pub = a["eps"] == 1
    target = x["eps"] == 1
    M = a["mu"][pub]
    R = a["rad"][pub, :, :, :1]
    Y = a["truth"][pub]
    D = (Y - M) / R
    block = a["block"][pub]
    X = Q[0]
    base = models[0]
    lo, hi = [np.broadcast_to(v, a["mu"].shape)[pub] for v in scale(s, a)]
    risks = []
    allaux = []
    for g in grid_reg:
        v = np.zeros_like(M)
        for z in np.unique(block):
            keep = block != z
            v[~keep] = apply(X[~keep], M[~keep], R[~keep], ridge(X[keep], D[keep], g))
        v = np.clip(v, lo, hi)
        risks.append(metrics(v, Y)["rmse"].mean())
        allaux.append(v)
    j = int(np.argmin(risks))
    g = grid_reg[j]
    U = allaux[j] - base
    B = base - Y
    weight = np.clip(-(B * U).mean() / max((U**2).mean() + 0.05 * (B**2).mean(), 1e-14), 0, 1)
    aux = apply(Q[1], x["mu"][target], x["rad"][target, :, :, :1], ridge(X, D, g))
    aux = np.clip(aux, *[np.broadcast_to(v, x["mu"].shape)[target] for v in scale(s, x)])
    pred[target] = models[1] + weight * (aux - models[1])
    return pred, models[1], aux, dict(weight=weight, ridge=g, cv=risks)


def evaluate(s, ds):
    a = get(s, "public")
    x = get(s, "primary")
    for d in ds:
        pred, model, aux, log = joint(s, a, x, d)
        key = f"{s}_d{d}"
        (result / (key + "_fit.json")).write_text(json.dumps(log))
        np.savez_compressed(result / (key + "_pred.npz"), field=pred, model=model, aux=aux)
        ix = x["eps"] == 1
        g = {k: v[ix] for k, v in x.items() if k in ["truth", "eps", "cond", "block", "seed"]}
        df = pd.concat(
            [
                rows(s, g, k, v)
                for k, v in [
                    ("joint", pred[ix]),
                    ("model", model),
                    ("aux", aux),
                    ("equal", 0.5 * (model + aux)),
                    ("legacy", x["our"][ix]),
                ]
            ]
        )
        df.to_csv(result / (key + "_evaluation.csv"), index=False)
        print(
            s,
            d,
            "risk",
            round(risk(d, 1), 3),
            "weight",
            round(log["weight"], 3),
            df.groupby("method").rmse.mean().round(5).to_dict(),
            flush=True,
        )


if __name__ == "__main__":
    print([(e, optimal(e)) for e in (1.0, 4.0)])
    for s in sys.argv[1:] or primary:
        evaluate(s, [1, 2, 3, 4])
