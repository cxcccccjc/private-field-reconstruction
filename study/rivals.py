"""Sensitivity of the primary endpoint to changing the comparison at deployment."""

from analysis import *
from tables import tab, names


def resample(n, L=2):
    rng = np.random.default_rng(50112 + L)
    x = (rng.integers(n, size=(20000, int(np.ceil(n / L)), 1)) + np.arange(L)) % n
    return np.eye(n)[x.reshape(20000, -1)[:, :n]].mean(1)


def rivals():
    df = collect()
    log = []
    for s in primary:
        y = df[df.scene == s].pivot_table(index=["block", "cond"], columns="method", values="rmse")[
            lit + ["field"]
        ]
        assert y.shape == (120, 18)
        Y = y.to_numpy().reshape(20, 6, -1)
        m = np.r_[np.full((1, 20), 0.05), resample(20)] @ Y.reshape(20, -1)
        m = m.reshape(len(m), 6, -1)
        ours = m[:, :, -1].mean(1)
        for scope, groups in [
            ("field", [list(range(6))]),
            ("budget", [[0, 1, 2, 4, 5], [3]]),
            ("setting", [[i] for i in range(6)]),
        ]:
            vs = sum(m[:, k, :-1].sum(1).min(1) for k in groups) / 6
            win = [lit[m[0, k, :-1].sum(0).argmin()] for k in groups]
            gain = 100 * (1 - ours / vs)
            a, b = np.quantile(gain[1:], [0.025, 0.975])
            log.append(
                dict(
                    scene=s,
                    scope=scope,
                    pcfr=ours[0],
                    competitor=vs[0],
                    gain=gain[0],
                    lo=a,
                    hi=b,
                    best=",".join(win),
                )
            )
    t = pd.DataFrame(log)
    t.to_csv(result / "rivals.csv", index=False)
    print(t.round(4).to_string(index=False))
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
        r"Source&Choice&NRMSE&Gain&95\% interval\\\midrule",
    ]
    for s in primary:
        for j, row in enumerate(t[t.scene == s].itertuples()):
            lines.append(
                (names[s] if j == 0 else "")
                + (
                    "&%s&%.4f&%.2f&$[%.2f,%.2f]$"
                    % (row.scope.capitalize(), row.competitor, row.gain, row.lo, row.hi)
                )
                + r"\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular*}"
    (tab / "rivals.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    rivals()
