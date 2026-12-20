"""Public, block-held-out choice of a local versus temporal inverse. No private training."""

from signed import *


def features(z, mu, R, width):
    if width == 0:
        return z, mu
    m = mu.mean(-1, keepdims=True)
    X = [z, (mu - m) / R]
    if width == 2:
        for inds in [np.maximum(0, np.arange(8) - 1), np.minimum(7, np.arange(8) + 1)]:
            X.extend([z[:, :, inds, :] * R[:, :, inds, :] / R, (m[:, :, inds, :] - m) / R])
    return np.concatenate(X, axis=-1), m


def calibrate(s, a, x, d, epsilon=1, ban=(), ignore=False, *, counts_by_phase=None):
    """Fit on public blocks and reconstruct with simulated or supplied marginal counts."""
    model = []
    Q = []
    Y = []
    for phase, y in [("public", a), ("primary", x)]:
        cs = measure(s, y, d, phase) if counts_by_phase is None else counts_by_phase[phase]
        ix = y["eps"] == epsilon
        m, z = zip(
            *(
                forward(cs[i], y["rad"][i, :, :, 0], y["mu"][i], y["errors"][i], d, epsilon)
                for i in np.where(ix)[0]
            )
        )
        lo, hi = [np.broadcast_to(v, y["mu"].shape)[ix] for v in scale(s, y)]
        model.append(np.clip(m, lo, hi))
        Q.append(np.stack(z))
        Y.append(dict(mu=y["mu"][ix], R=y["rad"][ix, :, :, :1], block=y["block"][ix], lo=lo, hi=hi))
    truth = a["truth"][a["eps"] == epsilon]
    B = model[0] - truth
    block = Y[0]["block"]
    candidates = []
    for width in [0, 1, 2]:
        if width in ban:
            continue
        M = Y[0]["mu"]
        R = Y[0]["R"]
        X, Z = features(Q[0], M, R, width)
        D = (truth - Z) / R

        def train(x, y, h):
            x = x.reshape(-1, x.shape[-1])
            y = y.reshape(-1, 8)
            xm, ym = x.mean(0), y.mean(0)
            return (
                xm,
                ym,
                np.linalg.solve(
                    (x - xm).T @ (x - xm) + len(x) * h * np.eye(len(xm)), (x - xm).T @ (y - ym)
                ),
            )

        for g in grid_reg:
            v = np.zeros_like(M)
            for z in np.unique(block):
                keep = block != z
                v[~keep] = apply(X[~keep], Z[~keep], R[~keep], train(X[keep], D[keep], g))
            v = np.clip(v, Y[0]["lo"], Y[0]["hi"])
            candidates.append((metrics(v, truth)["rmse"].mean(), width, g, v, train(X, D, g)))
    risk_cv, width, g, v, cf = min(candidates, key=lambda r: r[0])
    U = v - model[0]
    w = np.clip(-(B * U).mean() / max((U**2).mean() + 0.05 * (B**2).mean(), 1e-14), 0, 1)
    X1, Z1 = features(Q[1], Y[1]["mu"], Y[1]["R"], width)
    aux = np.clip(apply(X1, Z1, Y[1]["R"], cf), Y[1]["lo"], Y[1]["hi"])
    pred = model[1] + w * (aux - model[1])
    return pred, model[1], aux, dict(weight=w, ridge=g, width=width, cv=[t[:3] for t in candidates])


def test(s):
    a = get(s, "public")
    x = get(s, "primary")
    for e, d in [(1, 3), (4, 1)]:
        v, m, r, info = calibrate(s, a, x, d, e)
        ix = x["eps"] == e
        print(
            s,
            e,
            info["width"],
            round(info["weight"], 3),
            {
                k: np.round(metrics(y, x["truth"][ix])["rmse"].mean(), 5).item()
                for k, y in [("local", v), ("model", m), ("aux", r), ("old", x["our"][ix])]
            },
            flush=True,
        )
        if e == 1:
            np.savez_compressed(result / f"{s}_context.npz", field=v, model=m, aux=r)
            (result / f"{s}_context.json").write_text(json.dumps(info))


if __name__ == "__main__":
    for s in sys.argv[1:] or primary + new:
        test(s)
