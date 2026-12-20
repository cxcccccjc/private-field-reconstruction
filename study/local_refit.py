"""High-budget diagnostic. This is not the predeclared PCFR policy."""

from joint_control import *
import context as ct
from tables import tab, names


def test():
    rows2 = []
    configs = {}
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        r"Source&Signed&Joint&Local refit&PCFR\\\midrule",
    ]
    joint = pd.read_csv(result / "joint_readout.csv")
    for s in scenes + ["bike"]:
        a, x = packet(s, "public"), packet(s, "target")
        m, _, _, info = ct.calibrate(s, a, x, 1, 4)
        configs[s] = info
        mask = x["eps"] == 4
        f = rows(s, {k: v[mask] for k, v in x.items()}, "local", m)
        rows2.append(f)
        v = joint[joint.scene == s].groupby("method").rmse.mean()
        z = pd.read_csv(result / ("rental.csv" if s == "bike" else s + "_final.csv.gz"))
        ss = z.loc[(z.method == "Subset") & (z.eps == 4), "rmse"].mean()
        out = [ss, v.joint, f.rmse.mean(), v.field]
        lines.append(
            names.get(s, "Rentals")
            + "".join(
                ("&" + (r"\textbf{%.4f}" if round(n, 4) == round(min(out), 4) else "%.4f")) % n
                for n in out
            )
            + r"\\"
        )
    lines.append(r"\bottomrule\end{tabular*}")
    (tab / "high.tex").write_text("\n".join(lines))
    pd.concat(rows2).to_csv(result / "refit_local.csv", index=False)
    (result / "refit_local.json").write_text(json.dumps(configs))


if __name__ == "__main__":
    test()
