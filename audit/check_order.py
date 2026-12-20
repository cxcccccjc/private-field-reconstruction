"""Separate check of the direction bound, with decimal arithmetic.
The independent sum is on the frequency axis, truncated before the infinite tail.
It does not use the closed-form sampler, tan transform or probabilities in sign_limit.py.
"""

from decimal import Decimal as D, localcontext
from itertools import combinations, product


def view(widths):
    # There are K=5 keys including inactivity and three different keys in a message.
    # For a latent category, 24 of 80 reports contain it.
    match = D(1).exp()
    norm = D(56) + 24 * match
    assert sum(widths) == 8
    masses = [D(w) / 40 for w in widths] + [D(4) / 5]

    def reports(difference):
        latent = [
            mass * (1 + sign * (difference if key < 4 else 0)) / 2
            for key, mass in enumerate(masses)
            for sign in (1, -1)
        ]
        outcomes = []
        for keys in combinations(range(5), 3):
            for signs in product([0, 1], repeat=3):
                prob = sum(latent[2 * k + h] for k, h in zip(keys, signs))
                outcomes.append((1 + (match - 1) * prob) / norm)
        assert len(outcomes) == 80 and abs(sum(outcomes) - 1) < D("1e-40")
        return outcomes

    x, y = reports(D("0.25")), reports(D("-0.25"))
    terms = [((u * v).sqrt(), (u / v).ln()) for u, v in zip(x, y)]
    h = sum(p for p, _ in terms)
    assert abs(sum(p * r for p, r in terms)) < D("1e-40")
    return h, sum(p * r * r for p, r in terms) / h


def check():
    with localcontext() as ctx:
        ctx.prec = 48
        n = 2048
        first, a = view([2, 2, 2, 2])
        second, b = view([1, 2, 2, 3])
        # The omitted tail is nonnegative. The decreasing integrand makes every right sum conservative.
        # Slightly round pi upwards and both variances upwards for the numerical comparison.
        pi = D("3.141592653589793238462643383279503")
        stride = 8192
        value = D(0)
        a += D("1e-30")
        b += D("1e-30")
        for j in range(1, 8 * stride + 1):
            t2 = (D(j) / stride) ** 2
            value += ((1 - a * t2 / 2) * (1 - b * t2 / 2)) ** n / (t2 + D("0.25"))
        assert max(a, b) * 64 / 2 < 1
        rate = value * (first * second - D("1e-30")) ** n / (2 * pi * stride)
        print("Direct truncated lower sum for the PCFR order experiment", rate)
        assert D("0.224") < rate < D("0.22406")


if __name__ == "__main__":
    check()
