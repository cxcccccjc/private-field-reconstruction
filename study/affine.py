"""Propagate exact conditional contrast covariance through the public affine temporal estimator."""

from independent import *
from event_fit import prepare
from itertools import combinations
import subprocess


def laws():
    Z, P = sg.matrix(3, 1)
    a, b = sg.gains(3, 1)
    D0 = (Z[:, :8:2] - Z[:, 1:8:2]) / b
    Q = np.eye(10)[:, :8:2] - np.eye(10)[:, 1:8:2]

    def diag(P, D):
        np.testing.assert_allclose(P @ D, Q, atol=1e-10)
        S = np.einsum("ij,jk,jl->ikl", P, D, D)
        H = np.diagonal(S, axis1=1, axis2=2)
        np.testing.assert_allclose(S, H[:, None, :] * np.eye(4), atol=1e-10)
        np.testing.assert_allclose(H[::2], H[1::2], atol=1.0e-10)
        return H[::2]

    A = diag(P, D0)
    np.testing.assert_allclose(A, ((3 - a) / 5 + a * np.eye(5)[:, :4]) / b**2)
    U = np.zeros((120, 10), int)
    for i, u in enumerate(combinations(range(10), 3)):
        U[i, list(u)] = 1
    V = 1 + np.expm1(1.0) * U.T
    V /= V.sum(1, keepdims=True)
    H = diag(V, (U[:, :8:2] - U[:, 1:8:2]) / (b * 7 / 9))
    np.testing.assert_allclose(H, A * 9 / 7, atol=1.0e-11)
    h = {"PCFR": A, "Subset": H}
    Z, P, sizes, _ = ternary(1)
    for j, k in enumerate(["UE-M", "UE-W"]):
        C, B, base, h1, c1 = kernel(1, j)
        c = 10 / np.expm1(1)
        W = (c + 1) / (c + sizes) if j else np.ones_like(sizes)
        T = diag(P, (Z[:, :8:2] - Z[:, 1:8:2]) * W[:, None] / B)
        np.testing.assert_allclose(T, (c1 + h1 * np.eye(5)[:, :4]) / B**2, atol=1.0e-11)
        assert (T > A).all()
        h[k] = T
    h["Nine"] = prepare()[-1]
    return h


def phase_data(s, phase, r):
    data = packet(s, phase)
    idx = np.where(data["eps"] == 1)[0]
    rng = np.random.SeedSequence([240119 + r, scenes.index(s), int(phase == "target")])
    pair = rng.generate_state((len(data["eps"]) if r == 0 else len(idx)) * 2).reshape(-1, 2)
    d = {k: u[idx] for k, u in data.items()}
    d["record_seed"], d["codec_seed"] = (pair[idx] if r == 0 else pair).T
    return d


def fit(s, r):
    a = phase_data(s, "public", r)
    C = np.stack([sg.acquire_d(a, i, 3) for i in range(len(a["eps"]))])
    h = C.reshape(*a["mu"].shape[:-1], 2, 5, 2)
    sz = h.sum((-1, -2)) / 3
    Z = ((h[..., 0:4, 0] - h[..., 0:4, 1]) / (sz[..., None] * sg.gains(3, 1)[1])).reshape(
        a["mu"].shape
    )
    q = json.loads((result / f"{s}_independent{r}.json").read_text())["1field"]
    width = q["width"]
    ridge = q["ridge"]
    R = a["rad"][..., :1]
    X, U = ct.features(Z, a["mu"], R, width)
    x = X.reshape(-1, X.shape[-1])
    y = ((a["truth"] - U) / R).reshape(-1, 8)
    xm, ym = x.mean(0), y.mean(0)
    coef = np.linalg.solve(
        (x - xm).T @ (x - xm) + len(x) * ridge * np.eye(len(xm)), (x - xm).T @ (y - ym)
    )
    return width, (xm, ym, coef)


def events(d):
    y = d["truth"]
    F = np.zeros_like(y)
    M = np.zeros((*y.shape[:-1], 2, 5))
    W = np.zeros_like(y)
    n = int(d["ng"][0].sum())
    assert n == 2048 and np.all(d["ng"].sum(-1) == n)
    for i in range(len(y)):
        rs, cs = map(int, (d["record_seed"][i], d["codec_seed"][i]))
        r = draw_records(y[i], rs, n, 0.6, 0.0)
        g = np.random.default_rng(cs + 321)
        for a, t in np.ndindex(y[i].shape[:2]):
            for j, ix in enumerate(np.split(g.permutation(n), 2)):
                u = r["u"][a, t, ix]
                ok = r["A"][a, t, ix]
                k = np.where(ok, np.searchsorted(edges[j, 1:-1], u, side="right"), 4)
                z = (
                    np.clip(
                        (r["y"][a, t, ix] - np.interp(u, grid, d["mu"][i, a, t]))
                        / d["rad"][i, a, t, j],
                        -1,
                        1,
                    )
                    * ok
                )
                L = slice(4 * j, 4 * j + 4)
                u0 = (i, a, t, L)
                M[i, a, t, j] = np.bincount(k, minlength=5) / len(ix)
                F[u0] = np.bincount(k, weights=z, minlength=5)[:4] / len(ix)
                W[u0] = np.bincount(k, weights=z * z, minlength=5)[:4] / len(ix)
                g.random(len(ix))
                g.random(len(ix))
                g.integers(0, 10, len(ix))
    return F, M, W, n // 2


def design(d, model):
    mu = d["mu"]
    R = d["rad"][..., :1]
    width, coef = model

    def predict(Q):
        X, U = ct.features(Q, mu, R, width)
        return ct.apply(X, U, R, coef)

    # Map from input coordinates at window j to all output coordinates at window t.
    B = coef[2]
    A = np.zeros((8, 8, 8, 8))
    for t in range(8):
        A[t, :, t, :] = B[:8]
        if width == 2:
            A[max(t - 1, 0), :, t, :] += B[16:24]
            A[min(t + 1, 7), :, t, :] += B[25:33]
    F = np.random.default_rng(49301).standard_normal(mu.shape)
    np.testing.assert_allclose(
        predict(F) - predict(F * 0), np.einsum("bcjk,jkto->bcto", R * F, A), atol=1.0e-9
    )
    return predict, R**2 * (A * A).sum((2, 3))


def run(s):
    laws0 = laws()
    out = []
    for r in range(12):
        d = phase_data(s, "target", r)
        predict, J2 = design(d, fit(s, r))
        V, M, W, n = events(d)
        bias = (predict(V) - d["truth"]) ** 2
        for q, H in laws0.items():
            var = ((M @ H).reshape(V.shape) - W) / n
            noise = J2 * var
            for i in range(len(V)):
                out.append(
                    dict(
                        scene=s,
                        rep=r,
                        block=d["block"][i],
                        seed=d["seed"][i],
                        channel=q,
                        bias2=bias[i].mean(),
                        variance=noise[i].mean(),
                        mse=bias[i].mean() + noise[i].mean(),
                    )
                )
        print(s, r, flush=True)
    df = pd.DataFrame(out)
    df.to_csv(result / f"{s}_affine.csv", index=False)
    print(s, df.groupby("channel")[["bias2", "variance", "mse"]].mean(), flush=True)


def summary():
    z = pd.concat([pd.read_csv(result / f"{s}_affine.csv") for s in primary])
    g = z.groupby(["scene", "channel"])[["bias2", "variance", "mse"]].mean()
    g.to_csv(result / "affine_summary.csv")
    print(g.to_string())
    return g


if __name__ == "__main__":
    if sys.argv[1:]:
        if sys.argv[1] == "summary":
            summary()
        else:
            run(sys.argv[1])
    else:
        ps = [subprocess.Popen([sys.executable, __file__, s]) for s in primary]
        assert all([z.wait() == 0 for z in ps])
        summary()
