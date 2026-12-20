from pair_test import constants, CI
from sign_limit import bayes, edges, matrix, result
import numpy as np, pandas as pd
import hashlib, sys, subprocess
from pathlib import Path

root = Path(__file__).parent


def run(n, rho):
    k = round(rho * 100)
    rng = np.random.default_rng(np.random.SeedSequence([791427, k, n]))
    B, V, h = constants(1, n)
    Z, P = matrix(3, 1.0)
    # Directly score the full report pattern, prior to marginal key counting.
    a = 3 * np.expm1(1) / (10 + 3 * np.expm1(1))
    eta = a / 2
    t = Z[:, 8:].sum(1)
    s = Z[:, :8:2].sum(1) - Z[:, 1:8:2].sum(1)
    W = s / a
    R = 1 - (t - (3 - eta) / 5) / eta
    groups = []
    for g in [0, 1]:
        masses = rho * np.diff(edges[g])

        def out(x):
            q = np.r_[
                np.outer(masses, [(1 + x) / 2, (1 - x) / 2]).ravel(), np.full(2, (1 - rho) / 2)
            ]
            return q @ P

        p = out(0.25)
        q = out(-0.25)
        np.testing.assert_allclose(
            [p @ W, q @ W, p @ R, q @ R], [rho * 0.25, -rho * 0.25, rho, rho]
        )
        groups.append((p, q, np.column_stack((np.log(p / q), R / n, W / n))))
    z = np.zeros(4)
    empty = 0
    for i in range(10):
        batch = 5000
        order = 2 * rng.integers(0, 2, size=batch) - 1
        windows = []
        for d in [-1, 1]:
            moments = np.zeros((batch, 3))
            active = np.zeros(batch, dtype=int)
            for p, q, D in groups:
                H = np.empty((batch, len(p)), dtype=int)
                for u, law in [(1, p), (-1, q)]:
                    ix = d * order == u
                    null = 0.5 * (P[8] + P[9])
                    law_active = (law - (1 - rho) * null) / rho
                    users = rng.binomial(n // 2, rho, size=ix.sum())
                    active[ix] += users
                    H[ix] = rng.multinomial(users, law_active) + rng.multinomial(
                        n // 2 - users, null
                    )
                moments += H @ D
            empty += int((active == 0).sum())
            windows.append(moments.T)
        L, A, U = windows[0]
        M, C, O = windows[1]
        a0, a1 = CI(A, U, h)
        b0, b1 = CI(C, O, h)
        dir1 = (b0 > a1).astype(int) - (a0 > b1).astype(int)

        def error(y):
            return ((y * order < -1e-11) + 0.5 * (abs(y) <= 1e-11)).sum()

        z += np.array(
            [error(M - L), error(A * O - C * U), abs(dir1).sum(), (dir1 * order < 0).sum()]
        )
    # The probability that either underlying group is empty is at most 2(1-rho)^n.
    theory = bayes(rho, 1, n)
    return dict(
        **theory,
        pairs=50000,
        empty=empty,
        NP=z[0] / 50000,
        product=z[1] / 50000,
        issued=int(z[2]),
        wrong=int(z[3]),
        empty_upper=2 * (1 - rho) ** n,
    )


def schedule(k):
    y = []
    for n in [512, 1024, 2048, 4096, 8192, 16384]:
        q = run(n, k / 100)
        y.append(q)
        print(k, n, q["lower"], q["NP"], q["product"], q["issued"], q["wrong"], flush=True)
    pd.DataFrame(y).to_csv(result / f"limit_{k}.csv", index=False)


if __name__ == "__main__":
    assert (
        hashlib.sha256((root / "limit_plan.md").read_bytes()).hexdigest().upper()
        == (root / "limit_lock.txt").read_text().strip()
    )
    if sys.argv[1:]:
        schedule(int(sys.argv[1]))
    else:
        jobs = [subprocess.Popen([sys.executable, __file__, str(k)]) for k in [20, 60]]
        assert all([u.wait() == 0 for u in jobs])
