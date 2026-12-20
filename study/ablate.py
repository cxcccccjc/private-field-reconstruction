"""Mechanism and interpolation interventions. Process-isolated overrides reuse the frozen implementation."""

import context as ct, signed as sg
from field import *
from contextlib import contextmanager
from copy import deepcopy


@contextmanager
def intervention(name):
    save = dict(
        gains=sg.gains,
        clock=sg.clock,
        matrix=sg.matrix,
        draw_records=sg.draw_records,
        forward=ct.forward,
        measure=ct.measure,
    )
    geometry = edges.copy(), Tg.copy(), quad.copy()
    try:
        if name == "unrestricted":

            def ordinary(d, e):
                Y = np.zeros((120, 10), int)
                for j, z in enumerate(combinations(range(10), 3)):
                    Y[j, list(z)] = 1
                P = 1 + np.expm1(e) * Y.T
                return Y, P / P.sum(-1, keepdims=True)

            def gains_ss(d, e):
                a, b = save["gains"](d, e)
                c = b * (10 - d) / 9
                return c, c

            sg.gains = gains_ss
            sg.matrix = lru_cache(None)(ordinary)

            def forward_ss(H, R, mu, E, d, e):
                # Identical posterior rule with the proper second moment for collisions.
                _, b = gains_ss(d, e)
                H = H.reshape(-1, 2, 5, 2).astype(float)
                N = H.sum((2, 3)) / d
                f = H / N[:, :, None, None]
                W = sg.clock(H.sum(-1), d, e)
                M = np.einsum("gkj,igj->igk", Tg, W)
                pair = (
                    d
                    * (d - 1)
                    / 90
                    * (1 + np.expm1(e) * (M + (1 - M) * (d - 2) / 8))
                    / (1 + np.expm1(e) * d / 10)
                )
                pr = (d - b) / 5 + b * M - 2 * pair
                obs = (f[:, :, :4, 0] - f[:, :, :4, 1]).reshape(-1, 8) / b
                out = np.empty_like(mu)
                for c in range(len(mu)):
                    for t in range(8):
                        k = 8 * c + t
                        V = E[:, c].reshape(-1, 8) / R[c, t]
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
                            cov[ix, ix] += (np.diag(pr[k, g]) / b**2 - Dg.T @ Dg / len(Dg)) / N[
                                k, g
                            ]
                        est = center + cross @ np.linalg.solve(cov + np.eye(8) * 1e-12, obs[k] - z)
                        out[c, t] = mu[c, t] + R[c, t] * est
                return out, obs.reshape(mu.shape)

            ct.forward = forward_ss
        if name == "duplicate":
            edges[1] = edges[0]
            Tg[1] = Tg[0]
            quad[1] = quad[0]
        if name == "uniform":

            def flat(*a, **kw):
                W = save["clock"](*a, **kw)
                return np.broadcast_to(W.mean(-1, keepdims=True), W.shape)

            sg.clock = flat
        if name == "observed":

            def nearest(truth, *args, **kw):
                r = save["draw_records"](truth, *args, **kw)
                z = np.rint(r["u"] * 7).astype(int)
                r["u"] = grid[z]
                r["y"] = np.take_along_axis(truth, z, axis=-1)
                return r

            sg.draw_records = nearest

        def measure2(s, x, d, phase):
            if name in ("width", "full"):
                return save["measure"](s, x, d, phase)
            return np.stack([sg.acquire_d(x, i, d) for i in range(len(x["eps"]))])

        ct.measure = measure2
        yield
    finally:
        edges[:], Tg[:], quad[:] = geometry
        sg.clock = save["clock"]
        sg.draw_records = save["draw_records"]
        sg.matrix = save["matrix"]
        sg.gains = save["gains"]
        ct.measure = save["measure"]
        ct.forward = save["forward"]


def ablation(s):
    def subset(phase):
        Y = get(s, phase)
        ix = Y["eps"] == 1
        return {k: v[ix] for k, v in Y.items()}

    u, v = subset("public"), subset("primary")
    frames = []
    log = {}
    for j, d, e in [
        ("unrestricted", 3, 1),
        ("duplicate", 3, 1),
        ("uniform", 3, 1),
        ("persistence", 3, 1),
        ("observed", 3, 1),
        ("strict", 3, 0.5),
        ("middle", 2, 1.5),
        ("width", 1, 1),
        ("width", 2, 1),
        ("width", 4, 1),
    ]:
        if s not in primary and j not in ("width", "unrestricted"):
            continue
        if j == "width":
            # Preserve original packet indexing for the cached same-message comparisons.
            a = get(s, "public")
            x = get(s, "primary")
        else:
            a, x = deepcopy(u), deepcopy(v)
            for phase, y in [("public", a), ("primary", x)]:
                y["eps"] = np.full(len(y["eps"]), e, dtype=float)
                if j == "persistence":
                    q = np.load(data / f"{s}_last.npz")
                    mask = get(s, phase)["eps"] == 1
                    y["mu"] = np.broadcast_to(q[phase][mask, :, None, :], y["mu"].shape)
                    y["errors"] = np.broadcast_to(q["errors"], y["errors"].shape)
                    y["rad"] = np.broadcast_to(q["R"][..., None], y["rad"].shape)
        with intervention(j):
            pred, m, l, z = ct.calibrate(s, a, x, d, e)
            tag = j + str(d) if j == "width" else j
            log[tag] = z
            frames.append(rows(s, v, tag, pred).assign(eps=e))
    df = pd.concat(frames)
    df.to_csv(result / f"{s}_ablation.csv", index=False)
    (result / f"{s}_ablation.json").write_text(json.dumps(log))
    print(s, df.groupby("method").rmse.mean().round(5).to_dict(), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or scenes:
        ablation(s)
