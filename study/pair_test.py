"""Paired changes in active-sample means. No new measurements at inference."""

from factorial import *
from pathlib import Path
import hashlib


def verify_pair():
    k = Path(__file__).parent
    assert (
        hashlib.sha256((k / "pair_plan.md").read_bytes()).hexdigest().upper()
        == (k / "pair_lock.txt").read_text().strip()
    )


def constants(e, n, cap=0, error=0.05):
    d = sg.optimal(e)
    a, l = sg.gains(d, e)
    z = (d - a) / 5
    q = z + a
    # Active sign sum W and null inclusion T. The centered estimating function is
    # W/l + m(T-q)/a. Use a quadratic envelope for the variance at any m.
    B = max(d / l + q / a, (d - 1) / l + (1 - q) / a)
    diff = (d - 1) / 4 - z
    v = max((d - z) / l**2 + (z * (1 - z) + diff**2) / a**2, (d - q) / l**2 + q * (1 - q) / a**2)
    t = np.log(4 / error)
    h = np.sqrt(2 * v * t / n) + 2 * (B + 2) * t / (3 * n) + B * cap / n
    return B, v, h


def check_bounds():
    for e in [0.5, 1.0, 1.5, 4.0]:
        B, v, _ = constants(e, 2048)
        d = sg.optimal(e)
        a, l = sg.gains(d, e)
        Z, P = sg.matrix(d, e)
        W = Z[:, :8:2].sum(1) - Z[:, 1:8:2].sum(1)
        T = Z[:, 8:].sum(1)
        z = (d - a) / 5
        q = z + a
        for m in np.linspace(-1, 1, 17):
            H = W / l + m * (T - q) / a
            assert abs(H).max() <= B + 1.0e-10
            for r in np.linspace(-1, 1, 17):
                p = P[::2] * (1 + r) / 2 + P[1::2] * (1 - r) / 2
                np.testing.assert_allclose(p @ H, np.r_[np.full(4, r - m), 0], atol=1.0e-12)
                V = p @ (H**2) - (p @ H) ** 2
                np.testing.assert_allclose(
                    V[:4],
                    (d - z) / l**2
                    - r * r
                    + 2 * m * r * ((d - 1) / 4 - z) / a
                    + m * m * z * (1 - z) / a**2,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    V[4], (d - q) / l**2 + m * m * q * (1 - q) / a**2, atol=1e-10
                )
                assert V.max() < v + 1e-10


def CI(rho, v, h):
    denom = np.where(rho > 0, rho, 1.0)
    lo = np.maximum(-1.0, (v - h) / denom)
    hi = np.minimum(1.0, (v + h) / denom)
    ok = (rho > 0) & (hi >= lo)
    return np.where(ok, lo, -1), np.where(ok, hi, 1)


def calc(s):
    X = only(s, "primary")
    n = 2048
    R = X["rad"][..., :1]
    cases = []
    pilot = pd.read_csv(result / f"{s}_factorial.csv.gz")
    memory = {}
    for rep, (rho, inc) in enumerate([(0.2, 0), (0.2, 0), (0.6, 0), (0.2, 0.5), (0.6, 0.5)]):
        y = {**X}
        y["truth"] = np.clip(X["truth"] + inc * R, *scale(s, X))
        y["cond"] = np.full(len(y["seed"]), 4 if rho == 0.2 else 3)
        seed = np.random.SeedSequence([85231, primary.index(s), rep])
        y["record_seed"], y["codec_seed"] = seed.generate_state(len(y["seed"]) * 2).reshape(2, -1)
        mass = []
        vals = []
        for i, rs in enumerate(y["record_seed"]):
            rec = draw_records(y["truth"][i], int(rs), n, rho, 0.0)
            center = np.zeros_like(rec["y"])
            for j, t in np.ndindex(center.shape[:2]):
                center[j, t] = np.interp(rec["u"][j, t], grid, y["mu"][i, j, t])
            mass.append(rec["A"].mean(-1))
            vals.append((np.clip((rec["y"] - center) / R[i], -1, 1) * rec["A"]).mean(-1))
        mass = np.stack(mass)
        vals = np.stack(vals)
        for e in [1, 4]:
            y["eps"] = np.full_like(y["eps"], e)
            d = sg.optimal(e)
            a, l = sg.gains(d, e)
            C = np.stack([sg.acquire_d(y, i, d) for i in range(len(y["seed"]))]).sum(-2)
            mr = 1 - (C[..., 8:].sum(-1) / n - (d - a) / 5) / a
            mv = (C[..., :8:2].sum(-1) - C[..., 1:8:2].sum(-1)) / (n * l)
            for size in [1, 8]:
                B, V, h = constants(e, n * size)

                def combine(x):
                    return x.reshape(-1, size).mean(-1)

                r, v, pr, pv = map(combine, [mass, vals, mr, mv])
                if not rep:
                    memory[e, size] = r, v, pr, pv
                    continue
                r0, v0, pr0, pv0 = memory[e, size]
                assert min(r.min(), r0.min()) > 0
                num = r0 * v - r * v0
                hat = pr0 * pv - pr * pv0
                if e == 1 and size == 1:
                    prev = pilot[(pilot.rho == rho) & (pilot["shift"] == inc)]
                    np.testing.assert_allclose(prev.cross_true, num, atol=1e-12)
                    np.testing.assert_allclose(prev.cross_est, hat, atol=1e-12)
                la, ua = CI(pr0, pv0, h)
                lb, ub = CI(pr, pv, h)
                l0 = v0 / r0
                l1 = v / r
                fail = (la > l0) | (ua < l0) | (lb > l1) | (ub < l1)
                decision = (lb > ua).astype(int) - (ub < la).astype(int)
                wrong = (decision != 0) & ((l1 - l0) * decision <= 0)
                assert (fail | ~wrong).all()
                coord = np.unravel_index(np.arange(len(r)), mass.shape[:-1] + (8 // size,))
                mat = dict(
                    block=y["block"][coord[0]],
                    seed=y["seed"][coord[0]],
                    site=coord[1],
                    window=coord[2],
                    cross=num,
                    estimate=hat,
                    m0=l0,
                    m1=l1,
                    low0=la,
                    high0=ua,
                    low1=lb,
                    high1=ub,
                    eligible=(num > 0).astype(int),
                    flip=((num > 0) & (hat < 0)).astype(int),
                    decision=decision,
                    issued=abs(decision),
                    wrong=wrong.astype(int),
                    miss=fail.astype(int),
                )
                cases.append(
                    pd.DataFrame(mat).assign(
                        scene=s, rep=rep, rho=rho, shift=inc, eps=e, windows=size, radius=h
                    )
                )
    z = pd.concat(cases)
    z.to_csv(result / f"{s}_direction.csv.gz", index=False)
    print(s, len(z), "pairs including aggregations", flush=True)


if __name__ == "__main__":
    verify_pair()
    check_bounds()
    if sys.argv[1:]:
        calc(sys.argv[1])
    else:
        tasks = [subprocess.Popen([sys.executable, __file__, s]) for s in primary]
        assert all([x.wait() == 0 for x in tasks])
