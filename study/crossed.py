"""Jointly resample public/noise repetitions and paired temporal blocks, at epsilon one."""

import numpy as np, pandas as pd
from pathlib import Path
from check_fair import compute

root = Path(__file__).parent
out = root / "results"
tab = root.parent / "paper/tab"
tab.mkdir(exist_ok=True, parents=True)
sources = ["metro", "beijing", "occupancy"]


def summarize(allchannels=True):
    methods = ["field", "UE-M", "UE-W", "unrestricted"] + (["active"] if allchannels else [])
    ans = []
    vals = []
    for s in sources:
        dfs = [
            pd.read_csv(out / f"{s}_{u}{r}.csv")
            for r in range(12)
            for u in (["independent", "event"] if allchannels else ["independent"])
        ]
        df = pd.concat(dfs, ignore_index=True)
        df = df[df.eps == 1]
        assert len(df) == 12 * 100 * len(methods)
        assert not df.duplicated(["method", "rep", "seed", "block"]).any()
        g = df.pivot_table(index=["rep", "block"], columns="method", values="rmse")[methods]
        assert g.shape == (240, len(methods)) and np.isfinite(g.values).all()
        X = g.values.reshape(12, 20, len(methods))
        v = X.mean((0, 1))
        vals.append(dict(scene=s, **dict(zip(methods, v))))
        n = 20000
        rng = np.random.default_rng(53786)
        # All methods observed together in each paired draw.
        R = rng.integers(12, size=(n, 12))
        T = (rng.integers(20, size=(n, 10, 1)) + np.arange(2)) % 20
        T = T.reshape(n, 20)
        rp = np.eye(12)[R].mean(1)
        tp = np.eye(20)[T].mean(1)
        B = np.einsum("br,bt,rtm->bm", rp, tp, X, optimize=True)
        for j in [0, 4] if allchannels else [0]:
            for comp in [i for i in range(len(methods)) if i != j] + [-1, -2]:
                if comp < 0:
                    choices = (
                        [1, 2, 3] if comp == -1 else [i for i in range(len(methods)) if i != j]
                    )
                    ref = v[choices].min()
                    refB = B[:, choices].min(1)
                    name = "min3" if comp == -1 else "min4"
                else:
                    ref = v[comp]
                    refB = B[:, comp]
                    name = methods[comp]
                pair = (1 - B[:, j] / refB) * 100
                a, b = np.percentile(pair, [2.5, 97.5])
                ans.append(
                    dict(
                        scene=s,
                        method=methods[j],
                        comp=name,
                        rmse=v[j],
                        ref=ref,
                        gain=(1 - v[j] / ref) * 100,
                        lo=a,
                        hi=b,
                    )
                )
    x = pd.DataFrame(ans)
    print(pd.DataFrame(vals).round(6).to_string(index=False))
    print(x.round(5).to_string(index=False))
    if not allchannels:
        return
    pd.DataFrame(vals).to_csv(out / "crossed.csv", index=False)
    x.to_csv(out / "crossed_ci.csv", index=False)
    compute(out / "inactive.csv")
    table = pd.read_csv(out / "inactive.csv")
    text = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule",
        r"$\eps$ & PCFR & Refit & Optimum & $\rho^\star$ & Symbols\\\midrule",
    ]
    for q in table.itertuples():
        text.append(
            (
                "%g&%.4f&%.4f&%.4f&%.4f&%d"
                % (q.eps, q.pcfr_risk, q.pcfr_efficient, q.hi, q.rho, q.n_messages)
            )
            + r"\\"
        )
    (tab / "inactive.tex").write_text("\n".join(text + [r"\bottomrule\end{tabular*}"]))
    text = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        r"Source & PCFR & Nine & PCFR vs.\ three & Nine vs.\ PCFR\\\midrule",
    ]
    for v, label in zip(vals, ["Traffic", "Air", r"CO$_2$"]):

        def ci(a, b):
            i = x[(x.scene == v["scene"]) & (x.method == a) & (x.comp == b)].iloc[0]
            return r"$[%.2f,%.2f]$" % (i.lo, i.hi)

        text.append(
            "%s&%.4f&%.4f&%s&%s"
            % (label, v["field"], v["active"], ci("field", "min3"), ci("active", "field"))
            + r"\\"
        )
    (tab / "crossed.tex").write_text("\n".join(text + [r"\bottomrule\end{tabular*}"]))


if __name__ == "__main__":
    summarize()
