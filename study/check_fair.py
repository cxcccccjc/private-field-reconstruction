"""Exhaust the finite report laws and return lower/upper numerical brackets (double precision)."""

import math, itertools, csv
from pathlib import Path
from fair import check, evaluate, poly
import numpy as np
from scipy.optimize import brentq


def clients():
    Y = np.zeros((9, 9))
    Y[:8, :4] = np.repeat(np.eye(4), 2, axis=0) * np.tile([+1, -1], 4)[:, None]
    Y[:8, 4:8] = np.repeat(np.eye(4), 2, axis=0)
    Y[8, 8] = 1
    return Y


def measure(Q, D, e):
    # channel 9 by number of symbols, decoder number of symbols by 9
    Y = clients()
    scale = np.r_[np.ones(4), np.full(5, 0.25)]
    np.testing.assert_allclose(Q.sum(1), 1, rtol=0, atol=1.0e-11)
    assert np.all(Q > 0)
    assert np.max(np.ptp(np.log(Q), axis=0)) < e + 1e-11
    err = np.max(abs(Q @ D - Y))
    assert err < 1.0e-10, err
    moments = Q @ ((D**2) @ scale)
    np.testing.assert_allclose(moments[:8], moments[0], rtol=0, atol=2.0e-10)
    # Worst joint risk is attained by equally likely active cells and signs.
    worst = np.clip((moments[0] - moments[8] + 0.5) / 0.625, 0, 1)
    risk = worst * moments[0] + (1 - worst) * moments[8] - 0.25 * (worst**2 / 4 + (1 - worst) ** 2)
    return risk, worst, err


def channel(e):
    rho, f, gap, der, t, p, I = check(e)
    z = []
    Q = []
    for (j, r, x), q in zip(t, p):
        if q <= 1.0e-12:
            continue
        S = []
        for a in itertools.combinations(range(8), j):
            y = np.zeros(9)
            y[list(a)] = 1
            y[-1] = x
            if np.dot(y[:8:2], y[1:8:2]) == r:
                S.append(y)
        S = np.array(S)
        z.extend(S)
        Q.extend((1 + np.expm1(e) * S) * (q / len(S)))
    Q = np.array(Q).T
    z = np.array(z)
    return Q, rho, f - gap, z


def optimal(Q):
    # Construct an unbiased estimator from the full score, independently of type formulas.
    def at(rho):
        p = np.r_[np.full(8, rho / 8), 1 - rho]
        A = np.eye(9)[:8] - np.eye(9)[-1]
        score = (A @ Q / (p @ Q)).T
        fisher = (A @ Q) @ score
        D = p @ clients() + score @ np.linalg.solve(fisher, A @ clients())
        Y = Q @ ((D**2) @ np.r_[np.ones(4), np.full(5, 0.25)])
        return D, Y[0] - Y[8] + 0.5 - 0.625 * rho

    r = 0.0 if at(0.0)[1] < 0 else 1.0 if at(1.0)[1] > 0 else brentq(lambda x: at(x)[1], 0, 1)
    return at(r)[0], r


def pcfr(e, d):
    Z = []
    for ix in itertools.combinations(range(5), d):
        for bit in itertools.product([0, 1], repeat=d):
            x = np.zeros(10)
            x[2 * np.array(ix) + bit] = 1
            Z.append(x)
    Z = np.array(Z)
    P = 1 + np.expm1(e) * Z.T
    P = P / P.sum(1)[:, None]
    Q = np.vstack([P[:8], P[8:].mean(0)])
    lam = d / (10 / np.expm1(e) + d)
    eta = lam * (5 - d) / 4
    D = np.column_stack(
        [(Z[:, :8:2] - Z[:, 1:8:2]) / lam, (Z[:, ::2] + Z[:, 1::2] - (d - eta) / 5) / eta]
    )
    return Q, D


def compute(out):
    a = []
    for e, d in zip([0.5, 1.0, 1.5, 4.0], [3, 3, 2, 1]):
        Q, r, lo, z = channel(e)
        D, rf = optimal(Q)
        hi, rp, err = measure(Q, D, e)
        assert lo <= hi + 1.0e-10 and hi - lo < 1.0e-6, (lo, hi)
        H, U = pcfr(e, d)
        old, _, _ = measure(H, U, e)
        df, r2 = optimal(H)
        best, rh, err2 = measure(H, df, e)
        assert abs(rf - rp) < 1.0e-8
        print(e, lo, hi, old, best, err, len(D), len(U), r2)
        a.append(
            dict(
                eps=e,
                size=d,
                lo=lo,
                hi=hi,
                rho=rp,
                estimator_err=err,
                n_messages=len(D),
                pcfr_messages=len(U),
                pcfr_risk=old,
                pcfr_efficient=best,
                relative_gap=old / hi - 1,
            )
        )
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, list(a[0]))
        w.writeheader()
        w.writerows(a)


if __name__ == "__main__":
    compute(Path(__file__).with_name("inactive.csv"))
