"""Lower bound on errors of a compulsory binary comparison from all reports.
All numerical integration of the analytic lower bound uses decreasing right sums.
"""

from signed import edges, matrix, optimal, result
import numpy as np, pandas as pd


def bayes(rho, e, n, delta=0.5, bins=65536):
    d = optimal(e)
    Z, P = matrix(d, e)
    # t=tan(u)/2 in the Fourier representation. The rightmost endpoint is zero.
    u = np.arange(1, bins) * np.pi / (2 * bins)
    t2 = 0.25 * np.tan(u) ** 2
    affinity = 1.0
    integrand = np.ones_like(u)
    variances = []
    for g in [0, 1]:
        masses = rho * np.diff(edges[g])

        def output(x):
            q = np.r_[
                np.outer(masses, [(1 + x) / 2, (1 - x) / 2]).ravel(), np.full(2, (1 - rho) / 2)
            ]
            y = q @ P
            assert np.isclose(y.sum(), 1)
            return y

        p = output(delta / 2)
        q = output(-delta / 2)
        v = np.sqrt(p * q)
        h = v.sum()
        v /= h
        llr = np.log(p / q)
        assert abs(v @ llr) < 1.0e-12
        variance = v @ (llr**2)
        integrand *= np.maximum(0.0, 1 - 0.5 * t2 * variance) ** n
        affinity *= h**n
        variances.append(variance)
    lb = affinity * integrand.sum() / (2 * bins)
    # The simple affinity bound is an independent check against the Fourier bound.
    return dict(
        eps=e,
        rho=rho,
        n=n,
        delta=delta,
        affinity=affinity,
        variance=n * sum(variances),
        lower=lb,
        mesh_gap=affinity / (2 * bins),
        hellinger=0.5 * (1 - np.sqrt(max(0.0, 1 - affinity**2))),
    )


def main():
    log = []
    for rho in [0.2, 0.6]:
        for eps in [1, 4]:
            for n in [512, 1024, 2048, 4096, 8192, 16384]:
                log.append(bayes(rho, eps, n))
    q = pd.DataFrame(log)
    q.to_csv(result / "sign_limit.csv", index=False)
    print(q[q.n == 2048].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
