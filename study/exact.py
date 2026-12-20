"""Finite-sample sign-test inversion, accounting for replacements before taking the interval envelope."""

import certify as cm
from certify import *


def envelope(v):
    sub = (intervals[None, :, 0] >= intervals[:, None, 0]) & (
        intervals[None, :, 1] <= intervals[:, None, 1]
    )
    return np.stack([v[:, q].max(1) for q in sub], axis=1)


def cp(counts, d, e, n, cap, mask=A, delta=0.05, method="budget", close=True):
    m = np.einsum("wgkc,igk->wic", counts[:, :, :8].reshape(-1, 2, 4, 2), np.array(mask, dtype=int))
    b = cap * np.minimum(d, mask.sum(-1).max(-1))
    y = np.maximum(m - b[None, :, None], 0)
    p = betaincinv(np.maximum(y, 1), m[:, :, ::-1] + 1, delta / (2 * J))
    v = np.clip((2 * p - 1) / np.tanh(e / 2), 0, 1)
    v[y == 0] = 0
    return envelope(v) if close else v


def run():
    out = []
    times = []
    for s in primary:
        x = get(s, "primary")
        for c in range(6):
            ix = x["cond"] == c
            F = x["truth"][ix]
            M = x["mu"][ix]
            R = x["rad"][ix, :, :, :1]
            e = float(x["eps"][ix][0])
            n = int(x["ng"][ix][0].sum())
            d = optimal(e)
            b = int(n * 0.05) if c == 5 else 0
            C = measure(s, x, d, "primary")[ix].reshape(-1, 2, 10)
            truth = peaks(((F - M) / R).reshape(-1, 8))
            y = cp(C, d, e, n, b, close=False)
            if c == 3:
                for f in C.reshape(-1, 8 * F.shape[1], 2, 10):
                    t0 = time.perf_counter()
                    cp(f, d, e, n, b)
                    times.append(dict(scene=s, ms=(time.perf_counter() - t0) * 1000))
            for name, w in [
                ("Exact", y),
                ("Closed", envelope(y)),
                ("Hoeffding", bounds(C, d, e, n, b)),
                ("H-closed", envelope(bounds(C, d, e, n, b))),
            ]:
                for r in [0, 0.25, 0.5]:
                    p0 = truth > r
                    yes = w > r
                    out.append(
                        dict(
                            scene=s,
                            cond=c,
                            eps=e,
                            alarm=name,
                            r=r,
                            windows=len(C),
                            positive=p0.sum(),
                            tp=(yes & p0).sum(),
                            fp=(yes & (~p0)).sum(),
                            called=yes.any((1, 2)).sum(),
                            bad=(yes & (~p0)).any((1, 2)).sum(),
                            fail=(w > truth + 1e-12).any((1, 2)).sum(),
                        )
                    )
    z = pd.DataFrame(out)
    z.to_csv(result / "exact.csv", index=False)
    for cols in [["eps", "alarm", "r"], ["alarm", "r"]]:
        q = z.groupby(cols)[["positive", "tp", "fp", "bad", "called", "fail"]].sum()
        q["recall"] = q.tp / q.positive * 100
        print(q.round(3).to_string(), flush=True)
    t = pd.DataFrame(times)
    print(t.groupby("scene").ms.median(), flush=True)
    t.to_csv(result / "exact_time.csv", index=False)
    original = cm.bounds
    try:
        cm.bounds = cp
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cm.result = Path(tmp)
            cm.null()
            (result / "exact_null.csv").write_bytes((cm.result / "null.csv").read_bytes())
    finally:
        cm.bounds = original
        cm.result = result


if __name__ == "__main__":
    run()
