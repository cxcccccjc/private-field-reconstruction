"""Any-time-within-window excursions. Error control is across 38 directions in one site-window."""

from field import *
from scipy.special import betaincinv
from scipy.stats import binom

intervals = np.array(sorted(set((a, b) for E in edges for a, b in combinations(E, 2))))
J = len(intervals)
assert J == 19
# all complete cells with support inside the desired interval
A = (edges[None, :, :-1] >= intervals[:, 0, None, None]) & (
    edges[None, :, 1:] <= intervals[:, 1, None, None]
)
S = A.copy()
for j, (a, b) in enumerate(intervals):
    S[j, int(a in edges[0] and b in edges[0])] = 0
assert np.all(S.sum((1, 2)) > 0)


def bounds(counts, d, e, n, cap, mask=A, delta=0.05, method="budget"):
    # counts: site-windows x 2 x 10
    t = counts[:, :, :8].reshape(-1, 2, 4, 2).astype(float)
    m = np.einsum("wgkc,igk->wic", t, mask)
    l = np.minimum(d, mask.sum(-1).max(-1))
    B = cap * l[None, :]
    H = m.sum(-1)
    h = np.maximum(1, np.minimum(n, H))
    r = (np.exp(e) - 1) / (np.exp(e) + 1)
    if method == "naive":
        B = 0
    score = m[:, :, 0] - m[:, :, 1]
    tol = B + np.sqrt(2 * H * np.log(2 * J / delta))
    v = (np.stack([score, -score], axis=-1) - tol[:, :, None]) / (r * h[:, :, None])
    return np.clip(v, 0, 1)


def peaks(z):
    # Exact extrema of piecewise linear residuals, include both interval endpoints.
    hats = np.array(
        [
            [np.interp(q, grid, e) for e in np.eye(8)]
            for q in np.unique(np.r_[grid, intervals.ravel()])
        ]
    )
    nodes = np.unique(np.r_[grid, intervals.ravel()])
    a = z @ hats.T
    return np.stack(
        [
            np.stack([v[:, (nodes >= l) & (nodes <= u)].max(-1) for l, u in intervals], -1)
            for v in (a, -a)
        ],
        -1,
    ).clip(min=0)


def table(y):
    return y.reshape(-1, J * 2)


def score(s):
    x = get(s, "primary")
    nobs = len(x["eps"])
    fields = final(s, x)
    pred = fields["field"]
    out = []
    diagnostics = []
    dat = []
    for c in sorted(set(x["cond"])):
        i = x["cond"] == c
        F = x["truth"][i]
        M = x["mu"][i]
        R = x["rad"][i, :, :, :1]
        e = float(x["eps"][i][0])
        n = int(x["ng"][i][0].sum())
        d = optimal(e)
        b = int(n * 0.05) if c == 5 else 0
        C = measure(s, x, d, "primary")[i].reshape(-1, 2, 10)
        L = bounds(C, d, e, n, b)
        single = bounds(C, d, e, n, b, S)
        raw = bounds(C, d, e, n, 0)
        truth = peaks(((F - M) / R).reshape(-1, 8))
        est = peaks(((pred[i] - M) / R).reshape(-1, 8))
        records = F.shape[0] * F.shape[1] * F.shape[2]
        assert records == len(L)
        err = np.abs(truth - est)
        newerr = np.abs(truth - np.maximum(est, L))
        diagnostics.append(
            dict(
                scene=s,
                cond=c,
                windows=records,
                lower_violation=(L > truth + 1e-12).any((1, 2)).sum(),
                peak_mae=err.mean(),
                projected_mae=newerr.mean(),
                projected=(L > est + 1e-10).sum(),
                claims=(L > 0).sum(),
                full_windows=(L > 0).any((1, 2)).sum(),
            )
        )
        for r in [0, 0.25, 0.5]:
            pos = truth > r
            for mode, val in [
                ("Bound", L),
                ("Point", est),
                ("One view", single),
                ("Unadjusted", raw),
            ]:
                a = val > r
                tp = a & pos
                fp = a & (~pos)
                out.append(
                    dict(
                        scene=s,
                        cond=c,
                        eps=e,
                        d=d,
                        alarm=mode,
                        r=r,
                        windows=len(a),
                        questions=pos.size,
                        positive=pos.sum(),
                        tp=tp.sum(),
                        fp=fp.sum(),
                        called=a.any((1, 2)).sum(),
                        bad=fp.any((1, 2)).sum(),
                        possible=pos.any((1, 2)).sum(),
                    )
                )
    pd.DataFrame(out).to_csv(result / f"{s}_alarms.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(result / f"{s}_peak.csv", index=False)
    print(
        s,
        pd.DataFrame(diagnostics)[
            ["windows", "claims", "full_windows", "lower_violation", "projected"]
        ]
        .sum()
        .to_dict(),
        flush=True,
    )


def null():
    # Independent flat event-null, conditional on truthful latent key populations.
    # Inactive devices always transmit and honest signs are fair.
    rng = np.random.default_rng(307091)
    rows = []
    B = 10000
    n = 2048
    for e in [1, 4]:
        d = optimal(e)
        Z, P = matrix(d, e)
        for rate in [0, 0.01, 0.025, 0.05, 0.10]:
            r = int(rate * n)
            batch = []
            for g in (0, 1):
                # identities designated before random assignment, independent of honest reports
                if g == 0:
                    b0 = rng.hypergeometric(r, n - r, n // 2, size=B)
                L = b0 if g == 0 else r - b0
                p = np.r_[Tg[g] @ np.array([0.06, 0.12, 0.18, 0.24]), 0.40]
                honest = rng.multinomial(n // 2 - L, np.repeat(p / 2, 2) @ P) @ Z
                # Legal positive payload at terminal time. All signs positive, no null when possible.
                aim = np.zeros(10)
                aim[2 * (4 - d) : 8 : 2] = 1
                assert (Z == aim).all(-1).any()
                batch.append(honest + L[:, None] * aim)
            counts = np.stack(batch, axis=1)
            for cap in sorted(set([0, r, r // 2])):
                L = bounds(counts, d, e, n, cap)
                count = (L > 0).any((1, 2)).sum()
                rows.append(
                    dict(
                        eps=e,
                        d=d,
                        n=n,
                        attack=rate,
                        bad_devices=r,
                        declared=cap,
                        replicates=B,
                        errors=count,
                        rate=count / B,
                    )
                )
    pd.DataFrame(rows).to_csv(result / "null.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or scenes:
        score(s)
    null()
