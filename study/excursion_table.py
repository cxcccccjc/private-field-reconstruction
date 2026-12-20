from tables import tab, result, np, pd


def evidence():
    d = pd.read_csv(result / "exact.csv")
    q = (
        d[d.alarm == "Closed"]
        .groupby(["cond", "r"])[["windows", "positive", "tp", "bad", "fail"]]
        .sum()
    )
    text = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
        r"Setting & \multicolumn{3}{c}{True detections}&\multicolumn{3}{c}{False windows}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Threshold & 0 & 0.25 & 0.50 & 0 & 0.25 & 0.50\\\midrule",
    ]
    for i, name in enumerate(["Reference", "Small", "Large", "Tight", "Sparse", "Replacement"]):
        v = q.loc[i]
        assert (v.windows == 4800).all()
        np.testing.assert_array_equal(v.positive, [108446, 80040, 51109])
        text.append(name + "".join("&%d" % y for y in list(v.tp) + list(v.bad)) + r"\\")
    text += [r"\midrule Eligible&108446&80040&51109&4800&4800&4800\\", r"\bottomrule\end{tabular*}"]
    (tab / "excursions.tex").write_text("\n".join(text))


if __name__ == "__main__":
    evidence()
