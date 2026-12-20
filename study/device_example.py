"""One-device teaching implementation of PCFR. Uses only the Python standard library.

This example checks the interface between a handset and the count-based analysis.
It is separate from the vectorized simulator. A packet is a fixed-width binary
string. The channel parameters are public. The example omits enrollment,
transport, traffic protection, and defenses against implementation side channels.
"""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import exp, log
from secrets import randbelow

K = 5
CUTS = ((F(1, 4), F(1, 2), F(3, 4)), (F(1, 8), F(3, 8), F(5, 8)))
BUDGETS = (F(1, 2), F(1), F(3, 2), F(4))


def public_multiplier(epsilon):
    """Round exp(epsilon) down using exact rational arithmetic."""
    e = F(epsilon)
    if e not in BUDGETS:
        raise ValueError("Use one of the four paper budgets")
    value = term = F(1)
    for k in range(1, 64):
        term *= e / k
        value += term
    # Positive Taylor tail implies that the ratio is below exp(epsilon).
    return F((value * (1 << 64)) // 1, 1 << 64)


def gains(multiplier, d):
    x = d * (multiplier - 1)
    lam = x / (2 * K + x)
    eta = lam * (K - d) / (K - 1)
    return lam, eta


def objective(multiplier, d):
    lam, eta = gains(multiplier, d)
    return d / lam**2 + F(d * (K - d), 4 * K) / eta**2


@lru_cache(maxsize=4)
def public_codec(epsilon):
    m = public_multiplier(epsilon)
    d = min(range(1, K), key=lambda k: objective(m, k))
    lam, eta = gains(m, d)
    # Signed categories 2k and 2k+1 denote the positive and negative sign.
    legal = tuple(
        tuple(2 * k + s for k, s in zip(keys, signs))
        for keys in combinations(range(K), d)
        for signs in product(range(2), repeat=d)
    )
    width = (len(legal) - 1).bit_length()
    containing = tuple(tuple(i for i, z in enumerate(legal) if h in z) for h in range(2 * K))
    return d, lam, eta, legal, width, containing


def local_pair(forecast, radius, view, event):
    """Return a private cell and sign probability. Never include these in the packet."""
    if view not in (0, 1) or len(forecast) != 8 or F(radius) <= 0:
        raise ValueError("Invalid public context")
    if event is None:
        return K - 1, F(1, 2)
    u, y = map(F, event)
    if not 0 <= u <= 1:
        raise ValueError("Time must be normalized")
    i = min(6, int(u * 7))
    f = u * 7 - i
    center = (1 - f) * F(forecast[i]) + f * F(forecast[i + 1])
    residual = max(-1, min(1, (y - center) / F(radius)))
    return bisect_right(CUTS[view], u), (1 + F(residual)) / 2


def coin(p):
    return randbelow(p.denominator) < p.numerator


def encode(epsilon, forecast, radius, view, event):
    """Call once per assigned slot. Use event=None when inactive."""
    d, lam, _, legal, width, containing = public_codec(epsilon)
    cell, p = local_pair(forecast, radius, view, event)
    latent = 2 * cell + int(not coin(p))
    if coin(lam):
        eligible = containing[latent]
        rank = eligible[randbelow(len(eligible))]
    else:
        rank = randbelow(len(legal))
    return format(rank, f"0{width}b")


def unpack(epsilon, bits):
    _, _, _, legal, width, _ = public_codec(epsilon)
    if (
        not isinstance(bits, str)
        or len(bits) != width
        or any(b not in "01" for b in bits)
        or int(bits, 2) >= len(legal)
    ):
        raise ValueError("Invalid report")
    return legal[int(bits, 2)]


def aggregate(epsilon, reports):
    """One view, site and window. Check roster membership and attendance upstream."""
    _, lam, eta, _, _, _ = public_codec(epsilon)
    n = 0
    counts = Counter()
    for bits in reports:
        counts.update(unpack(epsilon, bits))
        n += 1
    if n == 0:
        raise ValueError("No reports")
    signed = tuple(F(counts[2 * k] - counts[2 * k + 1], n) / lam for k in range(K))
    d = public_codec(epsilon)[0]
    masses = tuple(
        F(1, K) + (F(counts[2 * k] + counts[2 * k + 1], n) - F(d, K)) / eta for k in range(K)
    )
    return tuple(counts[i] for i in range(2 * K)), masses, signed


def verify():
    example = (0,) * 8
    for v in (0, 1):
        for i, u in enumerate((F(0), *CUTS[v], F(1))):
            for y in (-4, -1, 0, 1, 4):
                assert local_pair(example, 1, v, (u, y)) == (
                    min(i, 3),
                    F(1 + max(-1, min(1, y)), 2),
                )
        assert local_pair(example, 1, v, None) == (4, F(1, 2))
        assert local_pair(tuple(range(8)), 1, v, (F(1, 2), F(7, 2)))[1] == F(1, 2)
    for eps, target in zip(BUDGETS, (3, 3, 2, 1)):
        d, lam, eta, legal, width, containing = public_codec(eps)
        assert d == target
        m = public_multiplier(eps)
        assert abs(float(m) - exp(float(eps))) < 1e-12
        # Check every valid binary word and every unused code. The decoded
        # moments must be unbiased for each possible input, in rational arithmetic.
        for i in range(1 << width):
            bits = format(i, f"0{width}b")
            if i < len(legal):
                assert unpack(eps, bits) == legal[i]
            else:
                try:
                    unpack(eps, bits)
                except ValueError:
                    continue
                raise AssertionError("Unused index accepted")
        law = []
        decoding = [aggregate(eps, [format(i, f"0{width}b")]) for i in range(len(legal))]
        for h, choices in enumerate(containing):
            row = [
                (1 - lam) / len(legal) + lam * (i in choices) / len(choices)
                for i in range(len(legal))
            ]
            assert sum(row) == 1
            assert all(
                q == (m if h in z else 1) / (len(legal) * (1 + (m - 1) * F(d, 2 * K)))
                for z, q in zip(legal, row)
            )
            for k in range(K):
                assert sum(q * a[1][k] for a, q in zip(decoding, row)) == int(k == h // 2)
                assert sum(q * a[2][k] for a, q in zip(decoding, row)) == int(k == h // 2) * (
                    -1
                ) ** (h % 2)
            law.append(row)
        assert all(max(c) / min(c) == m for c in zip(*law))
        for v in (0, 1):
            packets = [
                encode(eps, example, 1, v, obs)
                for obs in (None, (0, 0), (1, -2), (F(1, 8), 1), (0.51, 0.125))
            ]
            counts, masses, signed = aggregate(eps, packets)
            assert sum(counts) == len(packets) * d and sum(masses) == 1
        print(
            f"epsilon={float(eps):g} keys={d} valid={len(legal)} width={width} "
            f"max_log_ratio={log(float(m)):.12g} all exact checks passed"
        )


if __name__ == "__main__":
    verify()
