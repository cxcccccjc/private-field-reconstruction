from tables import *

lines = [
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule",
    r"Source&Shift&OUE&HR&Subset&Both&PCFR\\\midrule",
]
for s in primary:
    x = (
        pd.read_csv(result / f"{s}_shift.csv")
        .groupby(["stress", "method"])["rmse"]
        .mean()
        .unstack()
    )
    for j, (k, v) in enumerate([("high", "Level"), ("gap", "Gap"), ("noise", "Noise")]):
        vals = x.loc[k, ["OUE", "HR", "Subset", "Both", "field"]]
        numbers = [(r"\textbf{%.4f}" if y == vals.min() else "%.4f") % y for y in vals]
        lines.append(
            (r"\multirow{3}{*}{" + names[s] + "}" if not j else "")
            + "&"
            + v
            + "&"
            + "&".join(numbers)
            + r"\\"
        )
    if s != primary[-1]:
        lines.append(r"\midrule")
lines.append(r"\bottomrule\end{tabular*}")
(tab / "shift.tex").write_text("\n".join(lines))
p1 = pd.read_csv(result / "paired_mechanism.csv").query("best=='unrestricted'").set_index("scene")
q1 = (
    pd.read_csv(result / "gains.csv")
    .query("group=='published' and cond==3 and length==2")
    .set_index("scene")
)
lines = [
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
    r"Source&\multicolumn{2}{c}{Best in literature set}&\multicolumn{2}{c}{Subset with both fits}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r" &Gain&Interval&Gain&Interval\\\midrule",
]
for s in scenes:
    lines.append(
        names[s]
        + "".join("&%.2f&[%.2f, %.2f]" % (x.gain, x.lo, x.hi) for x in (q1.loc[s], p1.loc[s]))
        + r"\\"
    )
lines.append(r"\bottomrule\end{tabular*}")
(tab / "paired.tex").write_text("\n".join(lines))
