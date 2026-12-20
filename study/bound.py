"""Check the posterior polytope certificate for all signed groups, without symmetry reduction."""

from signed import *
from decimal import Decimal, localcontext
from scipy.optimize import minimize_scalar


def lower():
    report = []
    with localcontext() as c:
        c.prec = 48
        for eps in ["0.5", "1", "1.5", "4"]:
            e = Decimal(eps)
            m = optimal(float(e))
            t = Decimal(10) / (e.exp() - 1)
            g = Decimal(".25")
            h = Decimal(".8")

            def point(j, r):
                return (j - 2 * r) / (t + j) ** 2, (j + 2 * r - Decimal(j * j) / 5) / (
                    h * (t + j)
                ) ** 2

            u, v = point(m, 0)
            R = 1 / u + g / v
            vals = []
            for bits in product((0, 1), repeat=10):
                j = sum(bits)
                r = sum(bits[k] * bits[k + 1] for k in range(0, 10, 2))
                a, b = point(j, r)
                z = a / u**2 + g * b / v**2
                vals.append((j, r, z))
                w = 1 + np.expm1(float(e)) * np.array(bits, dtype=float)
                w = w.reshape(5, 2) / w.sum()
                np.testing.assert_allclose(
                    [np.sum(np.diff(w, axis=-1) ** 2), np.sum((w.sum(1) - 0.2) ** 2) / 0.64],
                    [float(a), float(b)],
                    atol=1e-14,
                )
            G = max(vv[2] for vv in vals)
            assert abs(float(R) - risk(m, float(e))) < 1e-10
            js = sorted(set(j for j, r, z in vals if abs(z - G) < Decimal("1e-32")))
            report.append(
                dict(
                    epsilon=eps,
                    d=m,
                    chosen_risk=float(R),
                    max_score=float(G),
                    maximum_j=",".join(map(str, js)),
                    upper_ratio=float(G / R),
                    lower=float(R * R / G),
                )
            )
    df = pd.DataFrame(report)
    df.to_csv(result / "lower.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    lower()
