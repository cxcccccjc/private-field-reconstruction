"""Separate changes in realized activity and the field on the same reports."""

from analysis import *
import signed as sg, context as ct
from ablate import intervention
import subprocess


def only(s, phase):
    x = get(s, phase)
    return {k: v[x["eps"] == 1] for k, v in x.items()}


def mass(counts, d=3, e=1.0):
    # totals over both views: last key is the null
    n = counts.sum((-1, -2)) / d
    cnt = counts.reshape(-1, 2, 5, 2).sum(-1)
    eta, _ = sg.gains(d, e)
    null = cnt[:, :, -1].sum(-1).reshape(n.shape) / n
    direct = 1 - (null - (d - eta) / 5) / eta
    smooth = sg.clock(cnt, d, e).sum(-1).mean(-1).reshape(n.shape)
    return direct, smooth


def expected():
    out = []
    for e in (1.0, 4.0):
        d = sg.optimal(e)
        a, _ = sg.gains(d, e)
        for r in [0.2, 0.6]:
            M = np.concatenate([Tg @ (r * np.arange(1, 5) / 10), np.full((2, 1), 1 - r)], axis=1)
            y = (d - a) / 5 + a * M
            y = np.repeat(y, 2, axis=-1) / 2
            raw, smooth = mass(y[None], d, e)
            assert abs(raw.item() - r) < 1e-13
            out.append(dict(eps=e, active=r, direct=raw.item(), fitted=smooth.item()))
    return pd.DataFrame(out)


def run(s):
    X = only(s, "primary")
    a = only(s, "public")
    n = 2048
    pc = {
        k: sg.measure(s, get(s, phase), 3, phase)[get(s, phase)["eps"] == 1]
        for k, phase in [("public", "public"), ("target", "primary")]
    }

    def decode(y, C, anchor=False):
        with intervention("full"):
            ct.measure = lambda scene, v, d, phase: pc["public"] if phase == "public" else C
            base = sg.clock
            if anchor:

                def project(H, d, e):
                    z = base(H, d, e)
                    eta, _ = sg.gains(d, e)
                    val = 1 - (d * H[:, :, -1].sum(1) / H.sum((1, 2)) - (d - eta) / 5) / eta
                    return z * np.clip(val, 0, 1)[:, None, None] / z.sum(-1, keepdims=True)

                sg.clock = project
            pred, _, _, log = ct.calibrate(s, a, y, 3, 1)
        return pred, log

    ref0 = np.load(result / f"{s}_context.npz")["field"]
    pred, log = decode(X, pc["target"])
    np.testing.assert_allclose(pred, ref0, rtol=0, atol=1e-10)
    anch, conf = decode(X, pc["target"], True)
    nom = pd.concat([rows(s, X, "field", pred), rows(s, X, "direct_scale", anch)])
    nom.to_csv(result / f"{s}_anchor.csv", index=False)
    eps = 1
    eta, _ = sg.gains(3, eps)
    rad = np.sqrt(np.log(2 / 0.05) / n) / eta

    def signed(y, counts, rho):
        target = []
        for i, rs in enumerate(y["record_seed"]):
            r = draw_records(y["truth"][i], int(rs), n, rho, 0.0)
            m = y["mu"][i]
            pred = np.zeros_like(r["y"])
            for a1, t1 in np.ndindex(m.shape[:2]):
                pred[a1, t1] = np.interp(r["u"][a1, t1], grid, m[a1, t1])
            target.append(
                (np.clip((r["y"] - pred) / y["rad"][i, ..., :1], -1, 1) * r["A"]).mean(-1)
            )
        v = counts[..., :8].reshape(*counts.shape[:-2], 8, 2).sum(-2)
        return np.stack(target), (v[..., 0] - v[..., 1]) / (n * sg.gains(3, 1.0)[1])

    def actual(x, rho):
        return np.stack(
            [
                draw_records(x["truth"][i], int(rs), n, rho, 0.0)["A"].mean(-1)
                for i, rs in enumerate(x["record_seed"])
            ]
        )

    M0 = actual(X, 0.6)
    M1, M2 = mass(pc["target"])
    nominal = pd.DataFrame(dict(active=M0.ravel(), direct=M1.ravel(), fitted=M2.ravel()))
    nominal.to_csv(result / f"{s}_activity.csv", index=False)
    print(
        s,
        nominal.mean().round(5).to_dict(),
        nom.groupby("method").rmse.mean().to_dict(),
        flush=True,
    )
    R = X["rad"][..., :1]
    A = []
    for rep, (rho, inc) in enumerate([(0.2, 0), (0.2, 0), (0.6, 0), (0.2, 0.5), (0.6, 0.5)]):
        y = {**X}
        y["truth"] = np.clip(X["truth"] + inc * R, *scale(s, X))
        y["cond"] = np.full(len(y["seed"]), 4 if rho == 0.2 else 3)
        seed = np.random.SeedSequence([85231, primary.index(s), rep])
        y["record_seed"], y["codec_seed"] = seed.generate_state(len(y["seed"]) * 2).reshape(2, -1)
        C = np.stack([sg.acquire_d(y, i, 3) for i in range(len(y["seed"]))])
        Z, log1 = decode(y, C)
        assert log1 == log
        r = actual(y, rho)
        direct, internal = mass(C)
        v, estimate = signed(y, C, rho)
        if rep == 0:
            v0, est0 = v, estimate
            r0, u0, h0, p0 = r, direct, internal, Z
            continue
        dt = r - r0
        dp = direct - u0
        ds = internal - h0
        F = ((y["truth"] - X["truth"]) / R).mean(-1)
        Fhat = ((Z - p0) / R).mean(-1)
        ids = np.indices(F.shape)
        arr = dict(
            cross_true=r0 * v - r * v0,
            cross_est=u0 * estimate - direct * est0,
            rho_prod=r * r0,
            est_prod=direct * u0,
            raw_moment=estimate - est0,
            i=ids[0],
            site=ids[1],
            window=ids[2],
            block=y["block"][ids[0]],
            delta_active=dt,
            direct=dp,
            smooth=ds,
            err_active=abs(dp - dt),
            level=F,
            recovered=Fhat,
            err_level=abs(Fhat - F),
            flag=abs(dp) > rad,
            not_covered=abs(dp - dt) > rad,
        )
        A.append(
            pd.DataFrame({k: v.ravel() for k, v in arr.items()}).assign(scene=s, rho=rho, shift=inc)
        )
    df = pd.concat(A)
    df.to_csv(result / f"{s}_factorial.csv.gz", index=False)
    print(
        s,
        "half-width",
        rad,
        df.groupby(["rho", "shift"])[
            [
                "delta_active",
                "direct",
                "smooth",
                "level",
                "recovered",
                "err_level",
                "flag",
                "not_covered",
            ]
        ]
        .mean()
        .round(4),
        flush=True,
    )


def summary():
    df = pd.concat([pd.read_csv(result / f"{s}_factorial.csv.gz") for s in primary])
    cols = [
        "cross_true",
        "cross_est",
        "rho_prod",
        "est_prod",
        "raw_moment",
        "delta_active",
        "direct",
        "smooth",
        "err_active",
        "level",
        "recovered",
        "err_level",
        "flag",
        "not_covered",
    ]
    stat = df.groupby(["rho", "shift"])[cols].mean()
    stat.to_csv(result / "factorial.csv")
    ci = []
    for (rho, j), g in df.groupby(["rho", "shift"]):
        rng = np.random.default_rng(29542)
        E = []
        for s in primary:
            a = g[g.scene == s]
            m = a.groupby("block")[cols].mean().to_numpy()
            f = (rng.integers(0, 20, size=(20000, 10, 1)) + np.arange(2)) % 20
            E.append(len(a) / len(g) * m[f].mean((1, 2)))
        pooled = np.sum(E, axis=0)
        den = pooled[:, cols.index("est_prod")]
        assert den.min() > 0
        lo, hi = np.quantile(pooled[:, cols.index("cross_est")] / den, [0.025, 0.975])
        ci.append(dict(rho=rho, shift=j, measure="adjusted", lo=lo, hi=hi))
        val = np.quantile(pooled, [0.025, 0.975], axis=0)
        ci.extend(dict(rho=rho, shift=j, measure=k, lo=x, hi=y) for k, x, y in zip(cols, *val))
    pd.DataFrame(ci).to_csv(result / "factorial_ci.csv", index=False)
    print(stat.round(5).to_string(), flush=True)
    out = expected()
    print(out)
    out.to_csv(result / "population.csv", index=False)
    tb = p.parent / "paper/tab"
    tb.mkdir(exist_ok=True, parents=True)
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule",
        r"Change&\multicolumn{3}{c}{Active fraction}&\multicolumn{2}{c}{Field level}&\multicolumn{2}{c}{MAE}\\\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" &True&Direct&Fit&True&Est.&Rate&Level\\\midrule",
    ]
    for rho, j, lab in [
        (0.2, 0, "Neither"),
        (0.6, 0, "Rate"),
        (0.2, 0.5, "Field"),
        (0.6, 0.5, "Both"),
    ]:
        v = stat.loc[(rho, j)]
        lines.append(
            lab
            + "".join(
                "&%.3f" % (0 if abs(v[k]) < 0.0005 else v[k])
                for k in [
                    "delta_active",
                    "direct",
                    "smooth",
                    "level",
                    "recovered",
                    "err_active",
                    "err_level",
                ]
            )
            + r"\\"
        )
    (tb / "factorial.tex").write_text("\n".join(lines + [r"\bottomrule\end{tabular*}"]))


if __name__ == "__main__":
    if sys.argv[1:]:
        if sys.argv[1] == "summary":
            summary()
        else:
            run(sys.argv[1])
    else:
        ps = [subprocess.Popen([sys.executable, __file__, s]) for s in primary]
        assert all([v.wait() == 0 for v in ps])
        summary()
