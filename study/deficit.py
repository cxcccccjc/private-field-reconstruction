"""Opposite-sign deficit bounds for full cells without conditioning on key membership."""

from exact import *
from signed import matrix


def extra(C, d, e, n, cap=0, delta=0.05):
    a, l = gains(d, e)
    beta = (d - a) / 5
    total = n // 2 - cap
    y = C[:, :, :8].reshape(-1, 2, 4, 2)[:, :, :, ::-1]
    if total <= 0:
        return np.zeros((len(C), J, 2))
    up = betaincinv(y + 1, np.maximum(total - y, 1), 1 - delta / 16)
    up[y >= total] = 1
    t = np.where(up < beta / 2, np.minimum(1.0, (beta + a - 2 * up) / l), 0)
    return np.stack([t[:, mask].max(axis=1) for mask in A], axis=1)


def scores(C, d, e, n, cap=0):
    C = np.asarray(C, dtype=np.int64)
    assert np.all(C.sum(-1) == n * d // 2)
    sign = cp(C, d, e, n, cap)
    deficit = extra(C, d, e, n, cap)
    both = np.maximum(cp(C, d, e, n, cap, delta=0.025), extra(C, d, e, n, cap, delta=0.025))
    return [("sign", sign), ("opposite", deficit), ("split", both)]


def draw(n, rng, v, count=10000):
    Z, P = matrix(3, 1.0)
    C = np.empty((count, 2, 10), dtype=int)
    for j in [0, 1]:
        pi = np.r_[np.diff(edges[j]), 0]
        dist = np.outer(pi, [(1 + v) / 2, (1 - v) / 2]).ravel()
        Q = dist @ P
        C[:, j] = rng.multinomial(n // 2, Q, size=count) @ Z
    return C


def run():
    a, l = gains(3, 1.0)
    print("ceiling", l * 0.375 / np.tanh(0.5) / ((3 - a) / 5 + a * 0.375), flush=True)
    log = []

    def add(C, n, truth, s, v, theta):
        for name, W in scores(C, 3, 1.0, n):
            for r in theta:
                istrue = truth > r
                yes = W > r
                log.append(
                    dict(
                        scene=s,
                        roster=n,
                        theta=r,
                        value=v,
                        method=name,
                        windows=len(C),
                        positive=istrue.sum(),
                        tp=(yes & istrue).sum(),
                        fp=(yes & ~istrue).sum(),
                        bad=(yes & ~istrue).any((1, 2)).sum(),
                        fail=(W > truth + 1.0e-10).any((1, 2)).sum(),
                        called=yes.any((1, 2)).sum(),
                    )
                )

    for s in primary:
        x = get(s, "primary")
        ix = x["cond"] == 3
        C = measure(s, x, 3, "primary")[ix].reshape(-1, 2, 10)
        V = peaks(((x["truth"][ix] - x["mu"][ix]) / x["rad"][ix, :, :, :1]).reshape(-1, 8))
        add(C, 2048, V, s, -1, [0.0, 0.25, 0.5])
    for n in [2048, 8192, 32768]:
        for v in [0.5, 1.0]:
            rng = np.random.default_rng(np.random.SeedSequence([142567, n, int(v * 2)]))
            C = draw(n, rng, v)
            truth = np.broadcast_to(np.array([v, 0.0]), (len(C), J, 2))
            add(C, n, truth, "uniform", v, [0.5])
    z = pd.DataFrame(log)
    z.to_csv(result / "deficit.csv", index=False)
    print(
        z[z.scene.isin(primary)]
        .groupby(["method", "theta"])[["positive", "tp", "fp", "bad", "called", "fail"]]
        .sum()
        .to_string()
    )
    print(z[z.scene == "uniform"].to_string(index=False))


if __name__ == "__main__":
    run()
