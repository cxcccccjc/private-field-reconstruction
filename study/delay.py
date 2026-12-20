"""Prospective experiment under delayed reference data. Supports public fitting without private targets."""

from delay_data import *
from records import draw_records
from channels import grid, edges
from signed import matrix, gains, optimal
from ue_pair import ternary, kernel
from exact import cp, peaks
from itertools import combinations
from functools import lru_cache
import subprocess

multipliers = (0.5, 1.0, 2.0, 4.0)
penalties = (0.0, 0.0001, 0.001, 0.01, 0.1)
channels = ("PCFR", "Subset", "UE-W")
r = store.parent / "results"


@lru_cache(None)
def law(e, name):
    d = optimal(e)
    if name == "UE-W":
        Z, P, size, _ = ternary(e)
        a, b, _, _, _ = kernel(e, 1)
        c = 10 / np.expm1(e)
        weight = (c + 1) / (c + size)
    else:
        a, b = gains(d, e)
        if name == "Subset" and d > 1:
            assert d == 3
            Z = np.zeros((120, 10))
            for i, ix in enumerate(combinations(range(10), d)):
                Z[i, list(ix)] = 1
            P = 1 + np.expm1(e) * Z.T
            P /= P.sum(1, keepdims=True)
            a = b = b * (10 - d) / 9
        else:
            Z, P = matrix(d, e)
        size = Z.sum(1)
        weight = np.ones(len(Z))
    pos = Z[:, :8:2]
    neg = Z[:, 1:8:2]
    D = np.c_[
        (pos - neg) * weight[:, None] / b,
        0.2 + (pos + neg - size[:, None] / 5) * weight[:, None] / a,
    ]
    t = np.eye(10)[:, :8:2]
    v = np.eye(10)[:, 1:8:2]
    np.testing.assert_allclose(P @ D, np.c_[t - v, t + v], atol=1e-12)
    assert np.max(P.max(0) / P.min(0)) <= np.exp(e) + 1.0e-10
    return Z, P, D, np.einsum("ij,jk,jl->ikl", P, D, D)


def rng(s, phase, block, rep, purpose, *args):
    return np.random.default_rng(
        np.random.SeedSequence(
            [8107361, sites.index(s), int(phase == "target"), block, rep, purpose, *args]
        )
    )


def views(A):
    z = 0 * A
    left = z.copy()
    left[:, 1:] = A[:, :-1]
    right = z.copy()
    right[:, :-1] = A[:, 1:]
    return A, left, right


def features(M, cal, U):
    return np.concatenate([np.ones(M.shape[:-1] + (1,)), M, cal, *views(U)], axis=-1)


def add_cov(C):
    B = np.zeros((len(C), 61, 61))
    for i, c in enumerate(views(C)):
        k = slice(13 + 16 * i, 29 + 16 * i)
        B[:, k, k] = c.sum(1)
    return B


def gram(X, Y, V=None):
    XX = X.transpose(0, 2, 1) @ X
    if V is not None:
        XX += add_cov(V)
    return XX, X.transpose(0, 2, 1) @ Y, (Y * Y).sum((1, 2))


def cv(grams, k):
    G, H, L = grams
    # One fit per held-out public episode followed by a fit with all episodes.
    g, h = [np.concatenate([a.sum(0) - a, a.sum(0, keepdims=True)]) for a in [G, H]]
    W = np.zeros((len(penalties), len(g), 61, 8))
    g = g[:, :k, :k]
    h = h[:, :k]
    I = np.eye(k)
    I[0, 0] = 0
    for i, ridge in enumerate(penalties):
        W[i, :, :k] = (
            np.linalg.pinv(g + ridge * g[:, 0, 0, None, None] * I, hermitian=True, rcond=1e-10) @ h
        )
    return W


def errors(grams, X, Y):
    G, H, C = grams
    X = X[:, :-1]
    Y = Y[:, :-1]

    def inner(A, B):
        return np.einsum("abij,cbij->ac", A, B, optimize=True)

    return (
        inner(G @ X, Y)
        - np.einsum("abij,bij->a", X, H)[:, None]
        - np.einsum("abij,bij->a", Y, H)[None, :]
        + C.sum()
    ) / (len(C) * 64)


def fit(X, Y, V=None, public=False, empirical=False):
    gs = gram(X, Y, V)
    P = cv(gs, 13 if public else 61 if empirical else 29)
    Q = P if public or empirical else cv(gs, 61)
    u = errors(gs, P, P).diagonal()[:, None]
    v = errors(gs, Q, Q).diagonal()[None, :]
    w = errors(gs, P, Q)
    t = np.clip((u - w) / np.maximum(u + v - 2 * w, 1e-14), 0.0, 1.0)
    if public or empirical:
        t[:] = 0.0
    risk = u * (1 - t) ** 2 + 2 * w * t * (1 - t) + v * t**2
    a, b = np.unravel_index(risk.argmin(), risk.shape)
    W = P[a, -1] * (1 - t[a, b]) + Q[b, -1] * t[a, b]
    assert np.isfinite(W).all() and risk[a, b] >= 0
    return W, dict(
        loss=float(risk[a, b]), alpha=float(t[a, b]), ridge1=penalties[a], ridge2=penalties[b]
    )


class Batch:
    def __init__(self, s, phase):
        self.s = s
        self.phase = phase
        d = dict(np.load(raw / (s + ".npz")))
        pred = dict(np.load(raw / f"{s}_forecast.npz"))
        self.N = int(d["N"])
        self.n = self.N // 2
        self.lo, self.hi = float(d["lo"][0]), float(d["hi"][0])
        self.starts = json.loads((store / (s + ".json")).read_text())["starts"][phase]
        self.M = pred[phase]
        self.R = pred["R"]
        self.y = np.array([d["y"][i : i + 8, 0] for i in self.starts])
        self.cal = np.array([d["cal"][i : i + 8] for i in self.starts])
        self.B = len(self.M)
        if s == "chicago":
            z = dict(np.load(raw / "events.npz"))
            self.events = z
            self.values = (z["duration"] - d["mean"][0]) / d["std"][0]
        self.cache = {}

    def schedule(self, b, rep):
        s = self.s
        t = self.starts[b]
        if s == "chicago":
            cnt = self.events["count"][t : t + 8]
            v = np.zeros((8, self.N))
            u = v.copy()
            ok = v.astype(bool)
            for j in range(8):
                a = self.events["index"][t + j, 0]
                c = cnt[j].sum()
                ok[j, :c] = True
                u[j, :c] = np.repeat(grid, cnt[j])
                v[j, :c] = self.values[a : a + c]
                np.testing.assert_allclose(
                    np.add.reduceat(v[j, :c], np.r_[0, np.cumsum(cnt[j])[:-1]]) / cnt[j],
                    self.y[b, j],
                    atol=1e-10,
                )
        else:
            seed = rng(s, self.phase, b, rep, 0).integers(0, 2**62)
            D = draw_records(self.y[b, None], int(seed), self.N)
            ok, u, v = (D[k][0] for k in ("A", "u", "y"))
        assign = rng(s, self.phase, b, rep, 1)
        pairs = []
        for j in range(8):
            r0 = (v[j] - np.interp(u[j], grid, self.M[b, j])) / self.R[j]
            for g, idx in enumerate(np.split(assign.permutation(self.N), 2)):
                k = np.where(
                    ok[j, idx], np.searchsorted(edges[g, 1:-1], u[j, idx], side="right"), 4
                )
                pairs.append((k, r0[idx] * (k < 4)))
        return pairs

    def moments(self, rep):
        if rep in self.cache:
            return self.cache[rep]
        L = np.empty((len(multipliers), self.B, 8, 2, 5, 4))
        for b in range(self.B):
            for j, (k, z) in enumerate(self.schedule(b, rep)):
                count = np.bincount(k, minlength=5)
                for l, m in enumerate(multipliers):
                    u = (z / m).clip(-1, 1)
                    L[l, b, j // 2, j % 2] = np.stack(
                        [
                            count,
                            *[
                                np.bincount(k, weights=v, minlength=5)
                                for v in (u, u * u, abs(z) > m)
                            ],
                        ],
                        axis=-1,
                    )
        self.cache[rep] = L
        return L

    def public(self, l, e, name):
        # Aggregated exact conditional first and second moments of a fresh message.
        A = self.moments(0)[l]
        Z, P, D, H = law(e, name)
        mass, sign, ss, _ = np.moveaxis(A, -1, 0)
        p = np.stack([mass + sign, mass - sign], axis=-1).reshape(self.B, 8, 2, 10) / 2
        X = (p @ (P @ D) / self.n).reshape(self.B, 8, 16)
        V = np.zeros((self.B, 8, 16, 16))
        for j in range(2):
            cov = np.einsum("bti,ijk->btjk", p[:, :, j, :], H)
            for i in range(4):
                cov[:, :, i, i] -= ss[:, :, j, i]
                cov[:, :, 4 + i, 4 + i] -= mass[:, :, j, i]
                cov[:, :, i, 4 + i] -= sign[:, :, j, i]
                cov[:, :, 4 + i, i] -= sign[:, :, j, i]
            V[:, :, 8 * j : 8 * j + 8, 8 * j : 8 * j + 8] = cov / (self.n * self.n)
        assert np.linalg.eigvalsh(V).min() > -1e-10
        return features(self.M, self.cal, X), V

    def release(self, l, e, name, rep):
        Z, P, D, H = law(e, name)
        X = np.empty((self.B, 8, 2, 8))
        C = np.empty((self.B, 8, 2, 10), int)
        key = 0 if name == "PCFR" or e == 4 and name == "Subset" else channels.index(name)
        if (l, rep) not in self.cache:
            # Couple latent signs for equal radii and across all reporting channels.
            h = np.zeros((self.B, 8, 2, 10), int)
            for b in range(self.B):
                u = rng(self.s, self.phase, b, rep, 2)
                for j, (k, z) in enumerate(self.schedule(b, rep)):
                    v = (z / multipliers[l]).clip(-1, 1)
                    sign = u.random(self.n) >= (1 + v) / 2
                    h[b, j // 2, j % 2] = np.bincount(k * 2 + sign, minlength=10)
            self.cache[l, rep] = h
        h = self.cache[l, rep]
        for b in range(self.B):
            draws = rng(self.s, self.phase, b, rep, 3, e, key).multinomial(h[b], P).sum(-2)
            X[b] = draws @ D / self.n
            C[b] = draws @ Z
        assert np.all(C.sum(-1) == self.n * optimal(e)) if name != "UE-W" else True
        return features(self.M, self.cal, X.reshape(self.B, 8, 16)), C


def policy(a):
    results = {}
    log = []
    Y = a.y - a.M
    public = features(a.M, a.cal, np.zeros((a.B, 8, 16)))
    only, meta = fit(public, Y, public=True)
    for e in (1, 4):
        results[e, "Forecast"] = (None, np.zeros_like(only), dict())
        results[e, "Public"] = (None, only, meta)
        for name in channels:
            options = []
            for l, m in enumerate(multipliers):
                F, V = a.public(l, e, name)
                W, detail = fit(F, Y, V)
                options.append((l, W, detail))
                log.append(dict(scene=a.s, eps=e, method=name, multiplier=m, **detail))
            results[e, name] = chosen = min(options, key=lambda z: z[2]["loss"])
            if name == "PCFR":
                results[e, "Unscaled"] = options[1]
                # Fit both an empirical ridge and a two-branch empirical blend on the same public draw.
                Ft, _ = a.release(chosen[0], e, name, 0)
                for tag, single in [("Ridge", True), ("Sample", False)]:
                    WW, desc = fit(Ft, Y, empirical=single)
                    results[e, tag] = (chosen[0], WW, desc)
        assert e == 1 or results[4, "PCFR"][0] == results[4, "Subset"][0]
        if e == 4:
            np.testing.assert_array_equal(results[4, "PCFR"][1], results[4, "Subset"][1])
    return results, log


def save_policy(s):
    a = Batch(s, "public")
    choices, cases = policy(a)
    pd.DataFrame(cases).to_csv(r / f"{s}_delay_grid.csv", index=False)
    book = []
    for (e, name), (l, W, q) in choices.items():
        book.append(
            dict(eps=e, method=name, index=l, scale=None if l is None else multipliers[l], **q)
        )
        print(s, e, name, l, q, flush=True)
    (store / f"{s}_choice.json").write_text(json.dumps(book, indent=1))
    np.savez_compressed(
        store / f"{s}_readout.npz", **{f"{e}_{name}": v[1] for (e, name), v in choices.items()}
    )
    return choices


def target(s, choices=None):
    verify()
    if choices is None:
        C = json.loads((store / f"{s}_choice.json").read_text())
        data = dict(np.load(store / f"{s}_readout.npz"))
        choices = {
            (row["eps"], row["method"]): (row["index"], data[f"{row['eps']}_{row['method']}"], row)
            for row in C
        }
    x = Batch(s, "target")
    scores = []
    alarms = []
    for rep in range(8):
        for e in (1, 4):
            releases = {}
            point = None
            for (eps, name), (l, W, q) in choices.items():
                if eps != e:
                    continue
                channel = name if name in channels else "PCFR"
                if l is None:
                    F = features(x.M, x.cal, np.zeros_like(x.M).repeat(2, axis=-1))
                else:
                    if (channel, l) not in releases:
                        releases[channel, l] = x.release(l, e, channel, rep)
                    F, C = releases[channel, l]
                # Server estimation ends before accessing the reference curve.
                pred = np.clip(x.M + F @ W, x.lo, x.hi)
                if name == "PCFR":
                    point = pred
                    if s != "chicago":
                        L = x.moments(rep)[l]
                        V = peaks(
                            ((x.y - x.M) / (x.R[None, :, None] * multipliers[l])).reshape(-1, 8)
                        )
                        closed = cp(C.reshape(-1, 2, 10), optimal(e), e, x.N, 0)
                        for j in range(x.B):
                            cells = slice(8 * j, 8 * j + 8)
                            true = V[cells] > 0
                            called = closed[cells] > 0
                            alarms.append(
                                dict(
                                    scene=s,
                                    eps=e,
                                    rep=rep,
                                    block=j,
                                    clipped=L[j, :, :, :4, 3].sum(),
                                    measured=L[j, :, :, :4, 0].sum(),
                                    windows=8,
                                    positive=true.sum(),
                                    tp=(true & called).sum(),
                                    bad=((~true) & called).any((1, 2)).sum(),
                                )
                            )
                if e == 4 and name == "Subset":
                    np.testing.assert_array_equal(point, pred)
                    np.testing.assert_array_equal(C, releases["PCFR", l][1])
                err = pred - x.y
                for b in range(x.B):
                    scores.append(
                        dict(
                            scene=s,
                            eps=e,
                            rep=rep,
                            block=b,
                            method=name,
                            rmse=np.sqrt((err[b] ** 2).mean()),
                            mae=abs(err[b]).mean(),
                        )
                    )
        print(s, rep, flush=True)
    if alarms:
        pd.DataFrame(alarms).to_csv(r / f"{s}_delay_alerts.csv", index=False)
    table = pd.DataFrame(scores)
    table.to_csv(r / f"{s}_delay.csv", index=False)
    print(s, table.groupby(["eps", "method"]).rmse.mean().round(6), flush=True)


if __name__ == "__main__":
    verify()
    if sys.argv[1:]:
        for s in sys.argv[2:]:
            if sys.argv[1] == "fit":
                save_policy(s)
            elif sys.argv[1] == "target":
                target(s)
            elif sys.argv[1] == "both":
                target(s, save_policy(s))
    else:
        jobs = [subprocess.Popen([sys.executable, __file__, "both", s]) for s in sites]
        assert all([z.wait() == 0 for z in jobs])
