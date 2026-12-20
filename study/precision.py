"""Compare full-alphabet efficiencies, matched readouts, and phase-separated replications."""

from ue_pair import *
from analysis import collect, bootstrap, lit
from tables import tab, names, header


def info():
    log = []
    for e in [0.5, 1.0, 1.5, 4.0]:
        K = 5
        c = 10 / np.expm1(e)
        h = 0.8
        ga = 0.25
        d = optimal(e)

        def pair(j, r):
            return np.array([j - 2 * r, (j + 2 * r - j * j / K) / h**2]) / (c + j) ** 2

        def cost(z):
            return 1 / z[0] + ga / z[1]

        mix = [(4, 0, 5 / 7), (4, 1, 2 / 7)] if e == 0.5 else [(d, 0, 1.0)]
        q = sum(w * pair(j, r) for j, r, w in mix)
        pts = np.array([pair(j, r) for j in range(11) for r in range(max(0, j - K), j // 2 + 1)])
        assert abs(max(pts @ (np.array([1, ga]) / q**2)) - cost(q)) < 1e-10
        # Construct the minimax channel and check unbiasedness and constant second moment at all input symbols.
        Z = []
        P = []
        for j, r, w in mix:
            z = np.array(
                [
                    bits
                    for bits in product((0, 1), repeat=10)
                    if sum(bits) == j and sum(bits[i] * bits[i + 1] for i in range(0, 10, 2)) == r
                ]
            )
            p0 = 1 + np.expm1(e) * z.T
            P.append(p0 * w / p0.sum(1, keepdims=True))
            Z.append(z)

        def verify(Z, P, q):
            n = Z.sum(1)[:, None]
            V = (Z[:, ::2] - Z[:, 1::2]) / (c + n) / q[0]
            M = (Z[:, ::2] + Z[:, 1::2] - n / K) / (h * (c + n)) / q[1]
            I = np.eye(10)
            m = I[:, ::2] + I[:, 1::2] - 0.2
            err = max(abs(P @ V - (I[:, ::2] - I[:, 1::2])).max(), abs(P @ M - m).max())
            assert err < 1e-12
            np.testing.assert_allclose(P @ (V**2 + ga * M**2).sum(1), cost(q), atol=1e-12, rtol=0)
            return err

        err = verify(np.vstack(Z), np.hstack(P), q)
        Z, P, sz, pi = ternary(e)
        t = sum(w * pair(j, 0) for j, w in enumerate(pi))
        err1 = verify(Z, P, t)
        log.append(
            dict(
                e=e,
                choice=d,
                pcfr=cost(pair(d, 0)),
                opt=cost(q),
                ue=cost(t),
                ratio=cost(t) / cost(pair(d, 0)),
                err_pc=err,
                err_ue=err1,
                empty=pi[0],
            )
        )
    df = pd.DataFrame(log)
    df.to_csv(result / "optimal.csv", index=False)
    print(df.to_string(index=False))


def closer():
    y = collect()
    a = (
        pd.concat([pd.read_csv(result / f"{s}_alarms.csv") for s in primary])
        .query("alarm=='Bound'")
        .groupby(["eps", "r"])[["windows", "positive", "tp", "fp", "called", "bad"]]
        .sum()
    )
    a["recall"] = a.tp / a.positive * 100
    print(a)
    a.to_csv(result / "strata.csv")
    df = []
    ln = []
    lines = []
    for s in scenes + ["bike"]:
        z = pd.read_csv(result / f"{s}_pckvue.csv")
        u = y[y.scene == s] if s != "bike" else pd.read_csv(result / "rental.csv")
        g = u[u.method == "field"]
        data1 = pd.concat([z, g])
        means = data1.groupby(["eps", "method"]).rmse.mean()
        ln.append(
            names.get(s, "Rentals")
            + "".join("&%.4f" % means.loc[e, k] for e in [1, 4] for k in ["UE-M", "UE-W", "field"])
            + r"\\"
        )
        for e in [-1, 1, 4]:
            v = data1 if e == -1 else data1[data1.eps == e]
            for b in ["UE-M", "UE-W"]:
                out, _ = bootstrap(v, [b])
                df.append(dict(source=s, eps=e, test=b, **out))
        if s in primary:
            a0 = get(s, "public")
            drop = set(zip(a0["block"], a0["seed"], a0["cond"]))
            d = u[~pd.MultiIndex.from_frame(u[["block", "seed", "cond"]]).isin(drop)].copy()
            d = d.groupby(["block", "cond", "method"]).rmse.mean().reset_index()
            assert d.groupby("method").size().eq(120).all()
            g0 = pd.read_csv(result / f"{s}_ablation.csv").query("method=='unrestricted'")
            v = pd.concat([g, g0, g[g.eps == 4].assign(method="unrestricted")])
            for key, score, peers in [
                ("Matched", v, ["unrestricted"]),
                ("No shared", d, lit),
                ("No sparse", u[u.cond != 4], lit),
            ]:
                out, _ = bootstrap(score, peers)
                df.append(dict(source=s, eps=-1, test=key, **out))
            w = u.groupby(["cond", "method"]).mae.mean().unstack()
            print(s, "MAE winners", sum(w.field < w[lit].min(axis=1)))
            if (result / f"{s}_independent11.csv").exists():
                k = pd.concat([pd.read_csv(result / f"{s}_independent{i}.csv") for i in range(12)])
                X = k[k.eps == 1].groupby(["rep", "method"]).rmse.mean().unstack()
                cols = ["UE-M", "UE-W", "unrestricted", "field"]
                print(s, X[cols].mean(), X[cols].std(), (X[cols].sub(X.field, axis=0) > 0).sum())
                lines.append(
                    names[s]
                    + "".join("&%.4f" % X[m].mean() for m in cols)
                    + "&%.4f" % X.field.std()
                    + r"\\"
                )
                X.to_csv(result / f"{s}_independent_means.csv")
                band, _ = bootstrap(k[k.eps == 1], ["unrestricted", "UE-M", "UE-W"])
                df.append(dict(source=s, eps=1, test="Independent", **band))
                logs = [
                    json.loads((result / f"{s}_independent{i}.json").read_text())["1field"]
                    for i in range(12)
                ]
                print(
                    "new replay",
                    s,
                    [t["width"] for t in logs],
                    np.round([t["weight"] for t in logs], 3),
                    band,
                )
        if s == "bike":
            for e in [1, 4]:
                out, _ = bootstrap(u[u.eps == e], ["Subset"])
                df.append(dict(source=s, eps=e, test="Subset", **out))
    df = pd.DataFrame(df)
    df.to_csv(result / "comparability.csv", index=False)
    print(
        df.query("test not in ('UE-M','UE-W') or source=='bike' or eps==-1")
        .round(5)
        .to_string(index=False)
    )

    def table(file, cols, head, rows):
        (tab / (file + ".tex")).write_text(
            "\n".join(
                [
                    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + r"@{}}\toprule",
                    head,
                    r"\midrule",
                    *rows,
                    r"\bottomrule\end{tabular*}",
                ]
            )
        )

    table(
        "matchedue",
        "lrrrrrr",
        header([r"$\epsilon=1$", r"$\epsilon=4$"], "UE-M & UE-W & PCFR", "Source", 3),
        ln,
    )
    if len(lines) == 3:
        table("redraw", "lrrrrr", r"Source&UE-M&UE-W&Subset&PCFR&SD\\", lines)


if __name__ == "__main__":
    info()
    closer()
