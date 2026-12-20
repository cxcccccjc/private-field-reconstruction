from analysis import *

paper = p.parent / "paper"
tab = paper / "tab"
tab.mkdir(parents=True, exist_ok=True)
overall = pd.read_csv(result / "overall.csv").set_index(["scene", "method"])
cond = pd.read_csv(result / "condition.csv").set_index(["scene", "cond", "method"])
abl = (
    pd.concat([pd.read_csv(result / f"{s}_ablation.csv") for s in scenes])
    .groupby(["scene", "method"])[["rmse", "mae", "shape", "diff"]]
    .mean()
)
gains = (
    pd.read_csv(result / "gains.csv")
    .query("length==2 and group=='published'")
    .set_index(["scene", "cond"])
)
nam = ["Traffic", "Air", "CO$_2$", "Jena", "Power", "ETTm1"]
names = dict(zip(scenes, nam))


def mk(name, raw, cols, head, caption="", digits=4, mark=True, extra=None):
    a = np.array([r[1] for r in raw])
    h = [r[0] for r in raw]
    vals = np.round(a, digits)
    order = [sorted(set(z))[:2] for z in vals.T]
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + r"@{}}",
        r"\toprule",
        head,
        r"\midrule",
    ]
    for j, (label, cell) in enumerate(zip(h, vals)):
        if "PCFR" in label and j == len(raw) - 1:
            lines.append(r"\midrule")
        if extra and j in extra:
            lines.append(extra[j])
        xs = []
        for i, x in enumerate(cell):
            v = f"{x:.{digits}f}"
            if name == "contrast" and x == min(cell[i % 2 :: 2]):
                v = r"\textbf{" + v + "}"
            elif name != "contrast" and mark and x in order[i]:
                v = (r"\textbf{" if x == order[i][0] else r"\underline{") + v + "}"
            xs.append(v)
        lines.append(label + "&" + "&".join(xs) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (tab / (name + ".tex")).write_text("\n".join(lines))


def header(group, metric="NRMSE & MAE", left="Method", multi=2):
    return (
        left
        + " & "
        + " & ".join(r"\multicolumn{" + str(multi) + "}{c}{" + label + "}" for label in group)
        + r"\\"
        + "\n"
        + "".join(
            r"\cmidrule(lr){" + str(2 + i * multi) + "-" + str(1 + (i + 1) * multi) + "}"
            for i in range(len(group))
        )
        + "\n &"
        + " & ".join([metric] * len(group))
        + r"\\"
    )


def pair(r):
    return [r.rmse, r.mae]


cites = ["time_dmf", "ttdi", "oscar", "pckv", "pckv", "oue", "hr", "subset"]


def pub():
    rows1 = []
    for (name, F), ref in zip(families.items(), cites):
        v = []
        for s in primary:
            best = min(F, key=lambda k: overall.loc[(s, k)].rmse)
            v += pair(overall.loc[(s, best)])
        rows1.append((name + r"~\cite{" + ref + "}", v))
    rows1.append((r"\textbf{PCFR}", sum([pair(overall.loc[(s, "field")]) for s in primary], [])))
    mk("pub", rows1, "lrrrrrr", header(nam[:3], "NRMSE & MAE"))
    mk(
        "inventory",
        [(k, sum([pair(overall.loc[(s, k)]) for s in primary], [])) for k in lit + ["field"]][:-1]
        + [rows1[-1]],
        "lrrrrrr",
        header(nam[:3], "NRMSE & MAE"),
    )
    labels = {
        "model": "Model fit",
        "aux": "Calibrated fit",
        "equal": "Equal weights",
        "our": "One key, categorical",
        "GLS": "GLS",
        "Scalar-D10": "Scalar",
        "mu": "Forecast",
        "Persistence": "Persistence",
        "GRR ridge": "GRR regression",
        "Public bias": "Bias correction",
        "field": r"\textbf{PCFR}",
    }
    mk(
        "control",
        [(v, sum([pair(overall.loc[(s, k)]) for s in primary], [])) for k, v in labels.items()],
        "lrrrrrr",
        header(nam[:3], "NRMSE & MAE"),
        digits=4,
        extra={3: r"\midrule", 8: r"\midrule"},
    )
    same = (
        pd.read_csv(result / "same_subset.csv")
        .query("method=='ridge'")
        .groupby("scene")[["rmse", "mae"]]
        .mean()
    )
    mk(
        "contrast",
        [
            (
                names[s],
                sum(
                    [pair(cond.loc[(s, 3, "our")]), pair(same.loc[s])]
                    + [pair(abl.loc[(s, "unrestricted")]), pair(cond.loc[(s, 3, "field")])],
                    [],
                ),
            )
            for s in scenes
        ],
        "lrrrrrrrr",
        header(
            ["One key, categorical", "Subset and ridge", "Subset and both fits", "PCFR"],
            "NRMSE & MAE",
            "Source",
        ),
    )
    mk(
        "transfer",
        [
            (
                ("PCKV-UE" if k == "UE-M" else k) if k != "field" else r"\textbf{PCFR}",
                sum([pair(cond.loc[(s, c, k)]) for s in scenes[3:] for c in [3, 0]], []),
            )
            for k in newlit + ["field"]
        ],
        "l" + "r" * 12,
        header(
            [n + r", $\epsilon=" + str(e) + "$" for n in nam[3:] for e in (1, 4)], "NRMSE & MAE"
        ),
    )
    rows1 = []
    for s in primary:
        for c in range(6):
            vals = [cond.loc[(s, c, k)].rmse for k in lit]
            rows1.append(
                (
                    s,
                    c,
                    [min(cond.loc[(s, c, i)].rmse for i in F) for F in families.values()]
                    + [cond.loc[(s, c, "field")].rmse],
                )
            )
    L = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}\toprule",
        r"Scene & Setting & TIME-DMF & TTDI & OSCAR & PCKV-GRR & PCKV-UE & OUE & HR & Subset & \textbf{PCFR}\\\midrule",
    ]
    for s, c, vals in rows1:
        if c == 0 and s != "metro":
            L.append(r"\midrule")
        label = r"\multirow{6}{*}{" + names[s] + "}" if c == 0 else ""
        condition = [
            "Reference",
            r"$N=512$",
            r"$N=4096$",
            r"$\epsilon=1$",
            r"$\rho=0.2$",
            r"$\alpha=0.05$",
        ][c]
        numbers = [f"{z:.4f}" for z in vals]
        for jj in range(len(vals)):
            if numbers[jj] == f"{min(vals):.4f}":
                numbers[jj] = r"\textbf{" + numbers[jj] + "}"
            elif numbers[jj] == f"{sorted(vals)[1]:.4f}":
                numbers[jj] = r"\underline{" + numbers[jj] + "}"
        L.append(label + "&" + condition + "&" + "&".join(numbers) + r"\\")
    (tab / "conditions.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular*}"]))
    L = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule",
        r"Source & Readout & Ridge & $\omega$ & $d=1$ & $d=3$\\\midrule",
    ]
    for s in scenes:
        k = json.loads((result / f"{s}_context.json").read_text())
        L.append(
            names[s]
            + "&"
            + ["Local", "Centered", "Adjacent"][k["width"]]
            + f"&{k['ridge']:g}&{k['weight']:.3f}&{abl.loc[(s, 'width1')].rmse:.4f}&{cond.loc[(s, 3, 'field')].rmse:.4f}"
            + r"\\"
        )
    (tab / "policies.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular*}"]))
    rows1 = []
    for k, v in [
        ("persistence", "Last window"),
        ("duplicate", "Repeated view"),
        ("uniform", "Uniform times"),
        ("unrestricted", "Subset response"),
        ("width1", "One key, moments"),
        ("width2", "Two keys"),
        ("width4", "Four keys"),
    ]:
        rows1.append((v, sum([pair(abl.loc[(s, k)]) for s in primary], [])))
    rows1.append((r"\textbf{PCFR}", sum([pair(cond.loc[(s, 3, "field")]) for s in primary], [])))
    mk("abl", rows1, "lrrrrrr", header(nam[:3], "NRMSE & MAE"))
    L = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        r"Source & Gain & $L=1$ & $L=2$ & $L=4$\\\midrule",
    ]
    df = (
        pd.read_csv(result / "gains.csv")
        .query("group=='published' and cond==-1")
        .set_index(["scene", "length"])
    )
    for s in scenes:
        L.append(
            names[s]
            + f"&{df.loc[(s, 2)].gain:.2f}"
            + "".join(f"&[{df.loc[(s, l)].lo:.2f}, {df.loc[(s, l)].hi:.2f}]" for l in (1, 2, 4))
            + r"\\"
        )
    (tab / "stat.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular*}"]))
    mk(
        "details",
        [
            (
                names[s],
                [cond.loc[(s, 3, k)][q] for q in ["shape", "diff"] for k in ["our", "field"]],
            )
            for s in scenes
        ],
        "lrrrr",
        header(["Shape error", "Increment error"], "Single & PCFR", "Source"),
        mark=False,
    )


if __name__ == "__main__":
    pub()
