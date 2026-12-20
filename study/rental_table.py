from tables import tab, result, pd

h = pd.read_csv(result / "rental.csv")
flat = pd.read_csv(result / "rental_control.csv")
joint1 = pd.read_csv(result / "joint_readout.csv")
h = pd.concat(
    [
        h,
        flat,
        pd.read_csv(result / "bike_pckvue.csv"),
        joint1[(joint1.scene == "bike") & (joint1.method == "joint")],
    ]
)
means = h.groupby(["eps", "method"])[["rmse", "mae"]].mean()
lines = [
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
    r"Method&\multicolumn{2}{c}{$\epsilon=1$}&\multicolumn{2}{c}{$\epsilon=4$}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r" &NRMSE&MAE&NRMSE&MAE\\\midrule",
]
for k, label in [
    ("OUE", "OUE"),
    ("HR", "HR"),
    ("Subset", "Subset"),
    ("UE-M", "PCKV-UE"),
    ("forecast", "Forecast"),
    ("single", "Single key"),
    ("Both", "Subset with both fits"),
    ("uniform", "Uniform times"),
    ("joint", "Joint regression"),
    ("UE-W", "Weighted UE"),
    ("field", r"\textbf{PCFR}"),
]:
    if k in ["forecast", "field"]:
        lines.append(r"\midrule")
    lines.append(
        label
        + "".join(
            (
                "&"
                + "&".join(
                    (r"\textbf{%.4f}" if y == means.loc[e][col].min() else "%.4f") % y
                    for col, y in means.loc[e, k].items()
                )
            )
            if (e, k) in means.index
            else r"&--&--"
            for e in [1, 4]
        )
        + r"\\"
    )
lines.append(r"\bottomrule\end{tabular*}")
(tab / "bike.tex").write_text("\n".join(lines))
