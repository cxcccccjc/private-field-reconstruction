"""Optional precision check for an alphabet with four pairs and one inactive event."""

import numpy as np
from scipy.optimize import minimize, brentq
import itertools as it


def poly(eps, m=4):
    E = np.exp(eps)
    t = np.array(
        [
            (j, r, x)
            for x in (0, 1)
            for j in range(2 * m + 1)
            for r in range(max(j - m, 0), 1 + j // 2)
            if j != 2 * m * x
        ]
    )
    j, r, x = t.T
    lo, hi = np.where(x == 0)[0], np.where(x == 1)[0]
    a, b = map(np.array, zip(*it.product(lo, hi)))
    den = 2 * m - j[b] + E * j[a]
    C = np.zeros((len(den), len(t)))
    C[np.arange(len(den)), a] = (2 * m - j[b]) / den
    C[np.arange(len(den)), b] = j[a] / den
    np.testing.assert_allclose(C @ (1 + (E - 1) * x), 1.0)
    np.testing.assert_allclose(C @ (1 + (E - 1) * j / (2 * m)), 1.0)
    y = j / (2 * m) - x
    vec = (E - 1) ** 2 * np.stack(
        [(j - 2 * r) / (4 * m), (j + 2 * r - j * j / m) / (4 * (m - 1)), y * y], axis=1
    )
    return t, C, y, vec


def evaluate(eps, rho, m=4, g=0.25):
    t, C, y, v = poly(eps, m)
    a = np.expm1(eps)
    s = 1 + a * (t[:, 2] + rho * y)
    M = v / s[:, None]
    Q = C @ M
    c = np.array([m, (m - 1) * g, (1 + 1 / m) * g])

    def val(info):
        return np.sum(c / info)

    z = np.argmax(np.min(Q / np.sqrt(c), axis=1))
    active = [z]
    w = np.ones(1)
    for itera in range(40):
        I = w @ Q[active]
        slope = Q @ (c / I**2)
        nxt = np.argmax(slope)
        v0 = val(I)
        gap = slope[nxt] - v0
        if gap < 3e-8 * v0:
            break
        if nxt in active:
            break
        active.append(nxt)
        w = np.r_[w, 0.0]
        S = Q[active]
        r = minimize(
            lambda u: val(u @ S) / v0,
            w,
            jac=lambda u: -S @ (c / (u @ S) ** 2) / v0,
            constraints={
                "type": "eq",
                "fun": lambda u: u.sum() - 1,
                "jac": lambda u: np.ones_like(u),
            },
            bounds=[(0, 1)] * len(w),
            method="SLSQP",
            options={"ftol": 1e-15, "maxiter": 1000},
        )
        active = [k for k, p in zip(active, r.x) if p > 1e-9]
        w = r.x[r.x > 1e-9]
        w /= w.sum()
    p = w @ C[active]
    der = np.sum((p * a * y / s)[:, None] * M * c / I**2)
    return v0, gap, der, t, p, I


def check(e):
    g = 0.25
    m = 4
    K = m + 1

    def d(rho):
        return evaluate(e, rho)[2]

    rho = 0.0 if d(0.0) <= 0 else 1.0 if d(1.0) >= 0 else brentq(d, 0, 1)
    b, gap, der, t, p, I = evaluate(e, rho)
    keys = {(tuple(map(int, typ))): float(q) for typ, q in zip(t, p) if q > 1e-9}
    costs = []
    for k in [1, 2, 3, 4]:
        l = k / (2 * K / np.expm1(e) + k)
        h = l * (K - k) / (K - 1)
        full = k / l**2 + g * k * (1 - k / K) / h**2

        def restricted(r):
            return full - ((k - h) / K + h * (1 - r)) / l**2 - g * (1 + 1 / m) * (r - m / K) ** 2

        u = np.clip(m / K + h / l**2 / (2 * g * (1 + 1 / m)), 0, 1)
        costs.append((float(full), k, restricted(u), u))
    old = min(costs)
    print(
        e,
        rho,
        "minimax",
        b,
        "gap",
        gap,
        "slope",
        der,
        "current",
        old,
        "ratio",
        old[2] / b,
        "keys",
        keys,
    )
    return rho, b, gap, der, t, p, I


if __name__ == "__main__":
    for e in [0.5, 1, 1.5, 4]:
        check(e)
