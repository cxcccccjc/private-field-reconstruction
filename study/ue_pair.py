"""Single-pair PCKV-UE. Matched latent sign and key draws, common forward and temporal estimator.
Also test the information-weighted histogram of the same ternary reports as a separate control."""

from joint_control import *
import channels as ch, signed as sg, context as ct
from rental import gen_event
from itertools import product
import functools
from contextlib import contextmanager


@functools.lru_cache(None)
def ternary(e):
    E = np.exp(e)
    b = 2 / (E + 3)
    p = E / (1 + E)
    a = 0.5
    # Enumerate legal outputs -1,0,1 using + as coordinate 2*k and - as 2*k+1.
    Y = np.array(list(product((0, 1, -1), repeat=5)))
    Z = np.stack([Y == 1, Y == -1], axis=-1).reshape(-1, 10).astype(int)
    U = Z.sum(1)
    P = []
    for j in range(10):
        t = Y[:, j // 2] * (1 - 2 * (j % 2))
        B = np.delete(Y, j // 2, axis=1)
        P.append(
            np.where(t == 0, 1 - a, np.where(t == 1, a * p, a * (1 - p)))
            * np.where(B == 0, 1 - b, b / 2).prod(1)
        )
    P = np.array(P)
    np.testing.assert_allclose(P.sum(1), 1, atol=1e-14)
    assert np.log((P.max(0) / P.min(0)).max()) <= e + 1e-12
    prob = []
    for j in range(6):
        w = U == j
        v = P[:, w]
        pm = v.sum(1)
        np.testing.assert_allclose(pm, pm[0], rtol=1e-13)
        prob.append(pm[0])
        Q = 1 + (E - 1) * Z[w].T
        np.testing.assert_allclose(v / pm[:, None], Q / Q.sum(1, keepdims=True), atol=1e-13)
    return Z, P, U, np.array(prob)


def kernel(e, weighted):
    Z, P, U, prob = ternary(e)
    g = np.arange(6)
    c = 10 / np.expm1(e)
    l = g / (c + g)
    a = l * (5 - g) / 4
    w = (c + 1) / (c + g) if weighted else np.ones(6)
    A = prob @ (w * a)
    B = prob @ (w * l)
    base = prob @ (w * (g - a) / 5)
    H = prob @ (w * w * a)
    C = prob @ (w * w * (g - a) / 5)
    q = P @ (Z * w[U, None])
    np.testing.assert_allclose(
        q[:, ::2] - q[:, 1::2], B * (np.eye(10)[:, ::2] - np.eye(10)[:, 1::2]), atol=1e-14
    )
    np.testing.assert_allclose(
        q[:, ::2] + q[:, 1::2], base + A * (np.eye(10)[:, ::2] + np.eye(10)[:, 1::2]), atol=1e-14
    )
    if not weighted:
        np.testing.assert_allclose(
            [base, A, B], [2 / (np.exp(e) + 3), 0.5 - 2 / (np.exp(e) + 3), 0.5 * np.tanh(e / 2)]
        )
    return A, B, base, H, C


def obtain(x, i, s):
    e = float(x["eps"][i])
    j0 = int(x["cond"][i])
    b0 = int(x["block"][i])
    v0 = int(x["seed"][i])
    rs = int(x["record_seed"][i]) if "record_seed" in x else v0 + 23 * b0 + 101 * j0
    cs = int(x["codec_seed"][i]) if "codec_seed" in x else v0 + 41 * b0 + 301 * j0
    n = int(x["ng"][i].sum())
    c = int(x["cond"][i])
    F = x["truth"][i]
    if s == "bike":
        t = int(x["start"][i])
        rec = gen_event(F, np.load(p / "bike/rental.npy")[t : t + 8])
    else:
        rec = draw_records(F, rs, n, 0.2 if c == 4 else 0.6, 0.05 if c == 5 else 0.0)
    Z, P, U, _ = ternary(e)
    group = np.random.default_rng(cs + 321)
    rng = np.random.default_rng(np.random.SeedSequence([cs, rs, 6719]))
    out = np.zeros((2, *x["counts"][i].shape[:-1], 11))
    for a, t in np.ndindex(F.shape[:2]):
        for j, ix in enumerate(np.split(group.permutation(n), 2)):
            u = rec["u"][a, t, ix]
            ok = rec["A"][a, t, ix]
            bad = rec["bad"][a, ix]
            k = np.where(ok, np.searchsorted(edges[j, 1:-1], u, side="right"), 4)
            z = (
                np.clip(
                    (rec["y"][a, t, ix] - np.interp(u, grid, x["mu"][i, a, t]))
                    / x["rad"][i, a, t, j],
                    -1,
                    1,
                )
                * ok
            )
            latent = 2 * k + (group.random(len(ix)) >= (1 + z) / 2)
            v = np.where(
                group.random(len(ix)) < sg.gains(1, e)[1], latent, group.integers(0, 10, len(ix))
            )
            v[bad] = 6
            assert np.array_equal(np.bincount(v, minlength=10), x["counts"][i, a, t, j])
            hist = rng.multinomial(np.bincount(latent[~bad], minlength=10), P).sum(0)
            hist[np.argmax(Z[:, 6] - Z[:, 7])] += bad.sum()
            assert hist.sum() == len(ix)
            out[0, a, t, j, :10] = hist @ Z
            c0 = 10 / np.expm1(e)
            out[1, a, t, j, :10] = (hist * ((c0 + 1) / (c0 + U))) @ Z
            out[:, a, t, j, 10] = len(ix)
    return out


@functools.lru_cache(None)
def param(e, w):
    return kernel(e, w)


def inverse(cs, R, mu, E, d, e, w):
    A, B, base, H, C = param(float(e), w)
    n = cs[..., 10].reshape(-1, 2)
    y = cs[..., :10].reshape(-1, 2, 5, 2)
    M = np.zeros((2, 5, 5))
    M[:, :4, :4] = Tg
    M[:, 4, 4] = 1
    M = (base + A * M) / (5 * base + A)
    f = y.sum(-1)
    f = f / np.maximum(f.sum(-1, keepdims=True), 1e-13)
    W = np.ones_like(f) / 5
    for j in range(75):
        mu1 = np.einsum("igj,gkj->igk", W, M)
        W *= np.einsum("igk,gkj->igj", f / mu1, M)
        W = np.maximum(W, 1e-7)
        W /= W.sum(-1, keepdims=True)
    W = W[:, :, :4]
    pr = C + H * np.einsum("gkj,igj->igk", Tg, W)
    obs = ((y[:, :, :4, 0] - y[:, :, :4, 1]) / n[:, :, None]).reshape(len(W), 8) / B
    out = np.empty_like(mu)
    for a in range(len(mu)):
        L = E[:, a].reshape(-1, 8)
        for t in range(8):
            k = 8 * a + t
            V = L / R[a, t]
            H1 = np.einsum("gj,gkju->gku", W[k], quad)
            D = (V @ ip).clip(-1, 1) @ H1.reshape(8, -1).T
            z = D.mean(0)
            center = V.mean(0)
            U = V - center
            J = D - z
            cov = J.T @ J / len(J)
            cross = U.T @ J / len(J)
            for g in range(2):
                ix = slice(4 * g, 4 * g + 4)
                Dg = D[:, ix]
                cov[ix, ix] += (np.diag(pr[k, g]) / B**2 - Dg.T @ Dg / len(Dg)) / n[k, g]
            est = center + cross @ np.linalg.solve(cov + np.eye(8) * 1e-12, obs[k] - z)
            out[a, t] = mu[a, t] + R[a, t] * est
    return out, obs.reshape(mu.shape)


def fit(s):
    a, x = packet(s, "public"), packet(s, "target")
    samples = {}
    for key, y in [("public", a), ("primary", x)]:
        samples[key] = np.stack([obtain(y, i, s) for i in range(len(y["eps"]))], axis=1)
    hist = {}
    scores = []
    orig = ct.measure, ct.forward
    try:
        for j, name in enumerate(["UE-M", "UE-W"]):
            ct.measure = lambda s, y, d, phase: samples[phase][j]
            ct.forward = lambda cs, R, mu, E, d, e: inverse(cs, R, mu, E, d, e, j)
            out = np.zeros_like(x["mu"])
            for e in [1, 4]:
                pred, _, _, log = ct.calibrate(s, a, x, 0, e)
                out[x["eps"] == e] = pred
                hist[name + str(e)] = log
            scores.append(rows(s, x, name, out))
    finally:
        ct.measure, ct.forward = orig
    df = pd.concat(scores)
    df.to_csv(result / f"{s}_pckvue.csv", index=False)
    (result / f"{s}_pckvue.json").write_text(json.dumps(hist))
    print(s, df.groupby(["method", "eps"]).rmse.mean().round(6).to_dict(), flush=True)


if __name__ == "__main__":
    for e in [1, 4]:
        print(e, ternary(e)[-1], kernel(e, 0), kernel(e, 1), flush=True)
    for s in sys.argv[1:] or scenes + ["bike"]:
        fit(s)
