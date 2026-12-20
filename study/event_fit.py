"""Estimator stress test for the inactive category. This is a separate ablation."""

from independent import *
from check_fair import channel, optimal as precise, measure as check_law
from functools import lru_cache
import subprocess


@lru_cache(None)
def prepare():
    P, _, _, Z = channel(1.0)
    D, _ = precise(P)
    risk, _, _ = check_law(P, D, 1.0)
    assert abs(risk - 29.466439) < 2e-6 and len(D) == 80
    # Preserve categorical order across even near-tied simplex solutions.
    ix = np.lexsort(Z.T[::-1])
    P = P[:, ix]
    D = D[ix]
    moments = np.einsum("ij,jk,jl->ikl", P, D[:, :4], D[:, :4])
    A = np.diagonal(moments, axis1=1, axis2=2)
    np.testing.assert_allclose(A[0:8:2], A[1:8:2], atol=1.0e-10)
    np.testing.assert_allclose(moments, np.eye(4) * A[:, None, :], atol=1.0e-10)
    return P, D, A[::2]


def signed_count(x, i):
    e = 1.0
    rs, cs = int(x["record_seed"][i]), int(x["codec_seed"][i])
    F = x["truth"][i]
    n = int(x["ng"][i].sum())
    rec = draw_records(F, rs, n, 0.6, 0.0)
    group = np.random.default_rng(cs + 321)
    rng = np.random.default_rng(np.random.SeedSequence([cs, rs, 91377]))
    P, D, _ = prepare()
    out = np.zeros_like(x["counts"][i], dtype=float)
    for a, t in np.ndindex(F.shape[:2]):
        for j, ix in enumerate(np.split(group.permutation(n), 2)):
            u = rec["u"][a, t, ix]
            ok = rec["A"][a, t, ix]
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
            assert np.array_equal(np.bincount(v, minlength=10), x["counts"][i, a, t, j])
            tau = np.minimum(latent, 8)
            hist = rng.multinomial(np.bincount(tau, minlength=9), P).sum(0)
            assert hist.sum() == len(ix)
            out[a, t, j, :9] = hist @ D / len(ix)
            out[a, t, j, 9] = len(ix)
    return out


def inverse9(cs, R, mu, E, d, e):
    assert e == 1 and d == 3
    A = prepare()[-1]
    n = cs[..., 9].reshape(-1, 2)
    y = cs[..., :9].reshape(-1, 2, 9)
    a, _ = sg.gains(d, e)
    freq = (d - a) / 5 + a * y[:, :, 4:]
    assert freq.min() > 0
    W = sg.clock(freq, d, e)
    U = np.einsum("gkj,igj->igk", Tg, W)
    law = np.concatenate([U, 1 - U.sum(-1, keepdims=True)], axis=-1)
    seconds = law @ A
    obs = y[:, :, :4].reshape(len(W), 8)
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
                cov[ix, ix] += (np.diag(seconds[k, g]) - Dg.T @ Dg / len(Dg)) / n[k, g]
            est = center + cross @ np.linalg.solve(cov + np.eye(8) * 1e-12, obs[k] - z)
            out[a, t] = mu[a, t] + R[a, t] * est
    return out, obs.reshape(mu.shape)


def run(s, r):
    d = [redraw(s, packet(s, u), u, r) for u in ["public", "target"]]
    a, x = [{k: v[z["eps"] == 1] for k, v in z.items()} for z in d]
    assert np.all(x["cond"] == 3)
    with intervention("full"):
        ct.measure = lambda s, y, d, phase: np.stack(
            [signed_count(y, i) for i in range(len(y["eps"]))]
        )
        ct.forward = inverse9
        v, _, _, log = ct.calibrate(s, a, x, 3, 1)
    z = rows(s, x, "active", v).assign(rep=r)
    z.to_csv(result / f"{s}_event{r}.csv", index=False)
    (result / f"{s}_event{r}.json").write_text(json.dumps(log))
    print(s, r, z.rmse.mean(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:]:
        for r in range(12):
            if not (result / f"{sys.argv[1]}_event{r}.csv").exists():
                run(sys.argv[1], r)
    else:
        procs = [subprocess.Popen([sys.executable, __file__, s]) for s in primary]
        assert all([z.wait() == 0 for z in procs])
