"""Finite channel checks, matched channel comparison and decoder times from counts."""

from analysis import *
from certify import bounds
from channels import design
import platform


def check():
    records = []
    for e in [0.5, 1.0, 1.5, 4.0]:
        design(float(e))
        for d in range(1, 5):
            Z, P = matrix(d, e)
            a, b = gains(d, e)
            V = (Z[:, ::2] - Z[:, 1::2]) / b
            T = (Z[:, ::2] + Z[:, 1::2] - d / 5) / a + 0.2
            np.testing.assert_allclose(P.sum(1), 1)
            for u in range(5):
                for v in range(5):
                    if u == v:
                        continue
                    np.testing.assert_allclose(P @ (V[:, u] * V[:, v]), 0, atol=1e-12)
            pi = np.random.default_rng(17).dirichlet(np.ones(10), size=80)
            A = pi[:, ::2] - pi[:, 1::2]
            B = pi[:, ::2] + pi[:, 1::2]
            obs = pi @ P
            risk_est = obs @ (V**2 + 0.25 * T**2).sum(1) - (A**2 + 0.25 * B**2).sum(1)
            target = risk(d, e) - (A**2 + 0.25 * (B - 0.2) ** 2).sum(1)
            np.testing.assert_allclose(target, risk_est, atol=1e-10, rtol=0)
            records.append(
                dict(
                    e=e,
                    d=d,
                    chosen=d == optimal(e),
                    payloads=len(Z),
                    log_ratio=np.log((P.max(0) / P.min(0)).max()),
                    risk=risk(d, e),
                    max_abs_error=abs(target - risk_est).max(),
                )
            )
    pd.DataFrame(records).to_csv(result / "check.csv", index=False)
    files = list(result.glob("singleton_14_*csv"))
    if len(files) == 14:
        v = pd.concat([pd.read_csv(f) for f in files])
        assert v[["scene", "i"]].drop_duplicates().shape[0] == len(v) == 1800
        assert (v[["our", "Base", "Auxiliary"]] == 0).all().all()


def timer(s):
    a, x = get(s, "public"), get(s, "primary")
    info = json.loads((result / f"{s}_context.json").read_text())
    w, g, width = [info[k] for k in ["weight", "ridge", "width"]]
    cs = measure(s, a, 3, "public")
    ix = a["eps"] == 1
    v = np.array(
        [
            forward(cs[i], a["rad"][i, :, :, 0], a["mu"][i], a["errors"][i], 3, 1)[1]
            for i in np.where(ix)[0]
        ]
    )
    r = a["rad"][ix, :, :, :1]
    X, Z = features(v, a["mu"][ix], r, width)
    X = X.reshape(-1, X.shape[-1])
    D = ((a["truth"][ix] - Z) / r).reshape(-1, 8)
    cf = (
        X.mean(0),
        D.mean(0),
        np.linalg.solve(
            (X - X.mean(0)).T @ (X - X.mean(0)) + len(X) * g * np.eye(X.shape[1]),
            (X - X.mean(0)).T @ (D - D.mean(0)),
        ),
    )
    X = measure(s, x, 3, "primary")
    ii = np.where(x["eps"] == 1)[0]
    expected = np.load(result / f"{s}_context.npz")["field"]
    L, H = [np.broadcast_to(v, x["mu"].shape) for v in scale(s, x)]
    rows = []
    for j in [-1] + list(range(len(ii))):
        i = ii[j]
        R = x["rad"][i, :, :, :1]
        mu = x["mu"][i]
        E = x["errors"][i]
        counts = X[i]
        N = int(x["ng"][i].sum())
        t0 = time.perf_counter()
        m, z = forward(counts, R[..., 0], mu, E, 3, 1)
        V, O = features(z[None], mu[None], R[None], width)
        f = np.clip(m, L[i], H[i])
        ans = f + w * (np.clip(apply(V, O, R, cf)[0], L[i], H[i]) - f)
        t1 = time.perf_counter()
        _ = bounds(counts.reshape(-1, 2, 10), 3, 1, N, 0)
        t2 = time.perf_counter()
        assert np.allclose(ans, expected[j], rtol=0, atol=1e-10)
        if j >= 0:
            rows.append(
                dict(
                    scene=s,
                    i=i,
                    sites=mu.shape[0],
                    reconstruction_ms=1e3 * (t1 - t0),
                    interval_ms=1e3 * (t2 - t1),
                    error=abs(ans - expected[j]).max(),
                )
            )
    return rows


if __name__ == "__main__":
    check()
    pair = []
    tim = []
    for s in scenes:
        a = pd.read_csv(result / f"{s}_ablation.csv")
        z = pd.read_csv(result / f"{s}_final.csv.gz")
        f = z[(z["eps"] == 1) & (z.method == "field")]
        u = pd.concat([a, f])
        for key in list(a.method.unique()) + ["field"]:
            sel = u[u.method == key]
            if key == "field":
                continue
            out, _ = bootstrap(u, [key])
            pair.append(dict(scene=s, **out))
        tim += timer(s)
    df = pd.DataFrame(pair)
    df.to_csv(result / "paired_mechanism.csv", index=False)
    print(df[df.best == "unrestricted"].round(5).to_string(index=False))
    h = pd.DataFrame(tim)
    h.to_csv(result / "timing.csv", index=False)
    print(h.groupby("scene")[["reconstruction_ms", "interval_ms", "error"]].median())
    print(platform.processor())
