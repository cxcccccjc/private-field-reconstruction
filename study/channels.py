"""Full general HR, optimized unary and fixed-cardinality subset reporting.
Sufficient statistics are generated conditionally on latent state histograms.
All output statistics use one legal message per registered device.
"""

from functools import lru_cache
from itertools import combinations
from scipy.linalg import hadamard
from records import draw_records
from experiment import *

grid = np.linspace(0, 1, 8)
edges = np.array([[0, 2, 4, 6, 8], [0, 1, 3, 5, 8]]) / 8
K = 10


@lru_cache(None)
def design(e):
    E = np.exp(e)
    B = 2 ** (int(np.ceil(np.log2(min(E, 2 * K)))) - 1)
    b = 2 ** int(np.ceil(np.log2(K / B + 1)))
    H = np.kron(np.eye(B), hadamard(b)[1:])[:K]
    d = min(range(1, K), key=lambda d: (d * E + K - d) ** 2 / (d * (K - d)))
    M = np.zeros((len(list(combinations(range(K), d))), K))
    for i, tup in enumerate(combinations(range(K), d)):
        M[i, list(tup)] = 1
    h = d * E / (d * E + K - d)
    a = (d - h) / (K - 1)

    def check(X, S):
        P = np.where(X, E, 1.0)
        P /= P.sum(1, keepdims=True)
        assert np.all(P.max(0) / P.min(0) < E + 1e-10)
        np.testing.assert_allclose(P @ S, np.eye(K), atol=1e-11)
        return P, S, int((S[:, 6] - S[:, 7]).argmax())

    return check(H == 1, H.T * (2 * B - 1 + E) / (E - 1)), check(M.T == 1, (M - a) / (h - a))


def acquire(x, i):
    n = int(x["ng"][i].sum())
    c = int(x["cond"][i])
    e = float(x["eps"][i])
    U = x["truth"][i]
    mu = x["mu"][i]
    seed = int(x["seed"][i])
    block = int(x["block"][i])
    rs = int(x["record_seed"][i]) if "record_seed" in x else seed + block * 23 + c * 101
    cs = int(x["codec_seed"][i]) if "codec_seed" in x else seed + block * 41 + c * 301
    d = draw_records(U, rs, n, 0.2 if c == 4 else 0.6, 0.05 if c == 5 else 0.0)
    g = np.random.default_rng(cs + 321)
    hr, ss = design(e)
    E = np.exp(e)
    lam = (E - 1) / (E + K - 1)
    q = 1 / (1 + E)
    rng = np.random.default_rng(np.random.SeedSequence([cs, rs, 9157]))
    counts = x["counts"][i]
    out = np.zeros((4, *counts.shape[:2], 2, 4))
    for a, t in np.ndindex(counts.shape[:2]):
        for j, idx in enumerate(np.split(g.permutation(n), 2)):
            v = d["u"][a, t, idx]
            use = d["A"][a, t, idx]
            bad = d["bad"][a, idx]
            key = np.where(use, np.searchsorted(edges[j, 1:-1], v, side="right"), 4)
            r = (
                np.clip(
                    (d["y"][a, t, idx] - np.interp(v, grid, mu[a, t])) / x["rad"][i, a, t, j], -1, 1
                )
                * use
            )
            truth = 2 * key + (g.random(len(idx)) >= (1 + r) / 2)
            z = np.where(g.random(len(idx)) < lam, truth, g.integers(0, 10, len(idx)))
            z[bad] = 6
            check = np.bincount(z, minlength=K)
            if not np.array_equal(check, counts[a, t, j]):
                raise RuntimeError(("D10 mismatch", i, c, rs, cs, a, t, j))
            mult = np.bincount(truth[~bad], minlength=K)
            # OUE: true coordinate with p=.5, others with q; conditional independence.
            ones = rng.binomial(mult, 0.5) + rng.binomial(mult.sum() - mult, q)
            ones[6] += bad.sum()
            values = [(ones / len(idx) - q) / (0.5 - q)]
            for P, S, hack in [hr, ss]:
                if P.shape[1] == K and np.allclose(P, np.eye(K) * lam + (1 - lam) / K):
                    zhat = check  # d=1 has the GRR law. Couple its coins.
                else:
                    zhat = rng.multinomial(mult, P).sum(0)
                    zhat[hack] += bad.sum()
                values.append(zhat @ S / len(idx))
            values.append((check / len(idx) - (1 - lam) / K) / lam)
            out[:, a, t, j] = np.array(values)[:, :8:2] - np.array(values)[:, 1:8:2]
    return out.reshape(4, *counts.shape[:2], 8)


grid_reg = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10])


def ridge(X, Y, g):
    X = X.reshape(-1, 8)
    Y = Y.reshape(-1, 8)
    x = X.mean(0)
    y = Y.mean(0)
    return x, y, np.linalg.solve((X - x).T @ (X - x) + len(X) * g * np.eye(8), (X - x).T @ (Y - y))


def apply(X, mu, R, m):
    x, y, A = m
    return mu + R * (y + (X - x) @ A)


def tune(s, a, X0, b, X1):
    pred = np.zeros_like(b["mu"])
    lo, hi = scale(s, a)
    lo = np.broadcast_to(lo, a["mu"].shape)
    hi = np.broadcast_to(hi, a["mu"].shape)
    logs = []
    for e in [1.0, 4.0]:
        mask = a["eps"] == e
        Y = a["truth"][mask]
        M = a["mu"][mask]
        R = a["rad"][mask, :, :, :1]
        D = (Y - M) / R
        X = X0[mask]
        block = a["block"][mask]
        risks = []
        for g in grid_reg:
            v = np.zeros_like(M)
            for z in np.unique(block):
                keep = block != z
                v[~keep] = apply(X[~keep], M[~keep], R[~keep], ridge(X[keep], D[keep], g))
            risks.append(metrics(np.clip(v, lo[mask], hi[mask]), Y)["rmse"].mean())
        g = grid_reg[np.argmin(risks)]
        logs.append(dict(eps=e, penalty=g, cv=risks))
        test = b["eps"] == e
        pred[test] = apply(X1[test], b["mu"][test], b["rad"][test, :, :, :1], ridge(X, D, g))
    return np.clip(pred, *scale(s, b)), logs


def run(s):
    a = get(s, "public")
    b = get(s, "primary")
    samples = []
    for phase, x in [("public", a), ("primary", b)]:
        F = np.stack([acquire(x, i) for i in range(len(x["seed"]))], axis=1)
        samples.append(F)
        print(s, phase, len(x["seed"]), "all GRR counts verified", flush=True)
    sheets = []
    logs = {}
    for i, k in enumerate(["OUE", "HR", "Subset", "GRR ridge"]):
        pred, logs[k] = tune(s, a, samples[0][i], b, samples[1][i])
        sheets.append(rows(s, b, k, pred))
    df = pd.concat(sheets)
    print(df.groupby("method")[["rmse", "mae"]].mean(), flush=True)
    (result / f"{s}_ridge.json").write_text(json.dumps(logs))
    np.savez_compressed(result / f"{s}_moments.npz", public=samples[0], target=samples[1])
    df.to_csv(result / f"{s}_channels.csv.gz", index=False)


if __name__ == "__main__":
    for s in sys.argv[1:] or primary:
        run(s)
