"""Verification and display of affine-field errors, signed variances, and the threshold experiment."""

from affine import laws
from tables import tab, primary, result, np, pd


def build():
    a = pd.concat([pd.read_csv(result / f"{s}_affine.csv") for s in primary])
    assert len(a) == 18000
    a = a.groupby(["channel", "scene"])[["mse", "bias2", "variance"]].mean()
    H = laws()
    T = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule",
        r"&\multicolumn{3}{c}{Second moment}&\multicolumn{3}{c}{Field MSE}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Channel&Same&Other&Null&Traffic&Air&CO$_2$\\\midrule",
    ]
    for k in ["UE-M", "UE-W", "Subset", "Nine", "PCFR"]:
        assert np.all(H[k][1:4, 0] - H[k][1, 0] < 1.0e-8)
        if k != "PCFR":
            assert (H[k] > H["PCFR"]).all()
        T.append(
            k
            + "".join("&%.3f" % H[k][i, 0] for i in [0, 1, 4])
            + "".join("&%.5f" % a.loc[(k, s), "mse"] for s in primary)
            + r"\\"
        )
    T.append(
        r"\midrule Bias$^2$&\multicolumn{3}{c}{Common readout}"
        + "".join("&%.5f" % a.loc[("PCFR", s), "bias2"] for s in primary)
        + r"\\"
    )
    (tab / "affine.tex").write_text("\n".join(T + [r"\bottomrule\end{tabular*}"]))
    v = pd.read_csv(result / "deficit.csv")
    t = (
        v[v.scene.isin(primary)]
        .groupby(["method", "theta"])[["positive", "tp", "fp", "bad", "called", "fail"]]
        .sum()
    )
    T = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule",
        r"Rule & \multicolumn{3}{c}{True detections}&\multicolumn{3}{c}{False windows}&Miss\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Threshold & 0 & 0.25 & 0.50 & 0 & 0.25 & 0.50 &\\\midrule",
    ]
    for name, key in [("Conditional", "sign"), ("Deficit", "opposite"), ("Split", "split")]:
        v = t.loc[key]
        assert np.all(v.positive == [108446, 80040, 51109])
        T.append(
            name + "".join("&%d" % z for z in list(v.tp) + list(v.bad) + [v.fail.iloc[0]]) + r"\\"
        )
    T.append(r"\midrule Eligible&108446&80040&51109&4800&4800&4800&4800\\")
    (tab / "deficit.tex").write_text("\n".join(T + [r"\bottomrule\end{tabular*}"]))


if __name__ == "__main__":
    build()
