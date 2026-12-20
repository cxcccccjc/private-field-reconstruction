"""Tables and chart for alternative readouts and the sign of a change."""

from pair_test import verify_pair
from tables import tab, names, primary, pd, np, result


def bridge():
    x = pd.read_csv(result / "bridge_summary.csv")
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}\toprule",
        r"&\multicolumn{4}{c}{Six-setting NRMSE}&\multicolumn{3}{c}{Reduction in units of A (\%)}&\multicolumn{3}{c}{Reduction of D relative to B (\%)}\\\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"Field &A&B&C&D& A to B&B to C&C to D&All runs&95\% interval&Distinct seeds\\\midrule",
    ]
    for s in primary:
        v = x[x.scene == s].set_index("subset")
        w = v.loc["all"]
        line = (
            names[s]
            + "".join("&%.5f" % w[i] for i in "ABCD")
            + "".join("&$%.2f$" % w[i] for i in ["forward", "channel", "decoder", "both"])
        )
        line += r"&$[%.2f,%.2f]$&$%.2f$\\" % (w.both_lo, w.both_hi, v.loc["retained", "both"])
        lines.append(line)
    (tab / "bridge.tex").write_text("\n".join(lines + [r"\bottomrule\end{tabular*}"]))


def evaluate():
    raw = pd.concat([pd.read_csv(result / f"{s}_direction.csv.gz") for s in primary])
    assert (
        len(raw) == 43200
        and not raw.duplicated(
            ["scene", "block", "seed", "site", "window", "rep", "eps", "windows"]
        ).any()
    )
    raw["pairs"] = 1
    assert (raw.wrong <= raw.miss).all()
    fields = ["pairs", "eligible", "flip", "issued", "wrong", "miss"]
    subset = ["scene", "eps", "windows", "rep"]
    z = raw.groupby(subset)[fields].sum().reset_index()
    z.to_csv(result / "direction_summary.csv", index=False)
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}\toprule",
        r"&&\multicolumn{3}{c}{Field alone}&\multicolumn{3}{c}{Field and activity}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Field&$\eps$&Pos.&Flip&Call&Pos.&Flip&Call\\\midrule",
    ]
    for s in primary + ["one", "eight"]:
        y = z[z.windows == (8 if s == "eight" else 1)]
        if s in primary:
            y = y[y.scene == s]
        for e in [1, 4]:
            name = names.get(s, "Pooled" if s == "eight" else "All")
            line = (name if e == 1 else "") + f"&{e}"
            for r in [3, 4]:
                a = y[(y.rep == r) & (y.eps == e)][["eligible", "flip", "issued"]].sum()
                line += "".join("&%d" % v for v in a.tolist())
            lines.append(line + r"\\")
        if s in ("one", primary[-1]):
            lines.append(r"\midrule")
    (tab / "directions.tex").write_text("\n".join(lines + [r"\bottomrule\end{tabular*}"]))
    print(z.groupby(["eps", "windows"])[fields].sum())


if __name__ == "__main__":
    verify_pair()
    bridge()
    evaluate()
