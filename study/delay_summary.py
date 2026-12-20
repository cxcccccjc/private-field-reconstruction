"""Summaries for delayed forecasts, the strong switched comparisons and the paired controls."""

from rivals import *
from delay_data import sites, store

labels = {"oil": "Oil", "kitchen": "Kitchen", "chicago": "Trips"}


def analyze(ss):
    cases = []
    alerts = []
    for s in ss:
        df = pd.read_csv(result / f"{s}_delay.csv")
        meta = json.loads((store / f"{s}.json").read_text())
        n = len(meta["starts"]["target"])
        assert df.shape[0] == n * 8 * 2 * 8
        assert not df.duplicated(["scene", "method", "block", "rep", "eps"]).any()
        assert df.groupby(["eps", "block", "method"]).size().eq(8).all()
        if s != "chicago":
            a = pd.read_csv(result / f"{s}_delay_alerts.csv").groupby("eps").sum(numeric_only=True)
        choices = json.loads((store / f"{s}_choice.json").read_text())
        for e in [1, 4]:
            y = df[df.eps == e]
            cfg = next(row for row in choices if row["eps"] == e and row["method"] == "PCFR")
            if s != "chicago":
                z = a.loc[e]
                alerts.append(
                    dict(
                        scene=s,
                        eps=e,
                        mult=cfg["scale"],
                        clip=100 * z.clipped / z.measured,
                        recall=100 * z.tp / z.positive,
                        bad=z.bad,
                        windows=z.windows,
                        tp=z.tp,
                        pos=z.positive,
                    )
                )
            for metric in ["rmse", "mae"]:
                M = y.pivot_table(index="block", columns="method", values=metric)
                u = np.vstack([np.full((1, n), 1 / n), resample(n)]) @ M.to_numpy()
                v = pd.DataFrame(u, columns=M.columns)
                if e == 4:
                    assert np.array_equal(v.PCFR, v.Subset)
                v["Matched"] = v[["Subset", "UE-W"]].min(axis=1)
                for key in v.columns:
                    gain = 100 * (1 - v.PCFR / v[key])
                    a1, a2 = np.quantile(gain[1:], [0.025, 0.975])
                    cases.append(
                        dict(
                            scene=s,
                            eps=e,
                            field=metric,
                            ref=key,
                            value=v[key][0],
                            pcfr=v.PCFR[0],
                            gain=gain[0],
                            lo=a1,
                            hi=a2,
                            blocks=n,
                            mult=cfg["scale"],
                            weight=cfg["alpha"],
                        )
                    )
    z = pd.DataFrame(cases)
    a = pd.DataFrame(alerts)
    print(
        z.query(
            'field=="rmse" and ref in ["Matched","UE-W","Ridge","Sample","Unscaled","Forecast","Public","Subset"]'
        )
        .round(4)
        .to_string(index=False)
    )
    print(a.round(4).to_string(index=False))
    if len(ss) < 3:
        return
    z.to_csv(result / "delay_summary.csv", index=False)
    a.to_csv(result / "delay_alerts.csv", index=False)
    tables(z, a)


def tables(z, a):
    v = z.set_index(["scene", "eps", "field", "ref"])
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
        r"& &\multicolumn{2}{c}{Kitchen, 20 episodes}&\multicolumn{2}{c}{Oil, 72 episodes}&\multicolumn{2}{c}{Chicago, "
        + str(v.loc[("chicago", 1, "rmse", "PCFR"), "blocks"])
        + r" episodes}&\multicolumn{2}{c}{Public choice}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"$\eps$&Method & NRMSE&MAE&NRMSE&MAE&NRMSE&MAE&Radius&Temporal weight\\\midrule",
    ]
    keys = ["Forecast", "Public", "UE-W", "Subset", "Unscaled", "Ridge", "Sample", "PCFR"]
    for e in [1, 4]:
        for i, k in enumerate(keys):
            line0 = (r"\multirow{8}{*}{" + str(e) + "}" if not i else "") + "&" + k
            for s in sites:
                for f in ["rmse", "mae"]:
                    t = v.loc[(s, e, f, k)].value
                    best = min(v.loc[(s, e, f, key)].value for key in keys)
                    line0 += (
                        "&" + (r"\textbf{%.4f}" if round(t, 4) == round(best, 4) else "%.4f")
                    ) % t
            if k in ["PCFR", "UE-W", "Subset", "Sample", "Ridge", "Unscaled"]:
                name = {"UE-W": "UE-W", "Subset": "Subset"}.get(k, k)
                q = []
                for s in sites:
                    data = json.loads((store / f"{s}_choice.json").read_text())
                    q.append(
                        next(item for item in data if item["eps"] == e and item["method"] == name)
                    )
                line0 += (
                    "&"
                    + ", ".join("%g" % d["scale"] for d in q)
                    + "&"
                    + ", ".join("%.2f" % d["alpha"] for d in q)
                )
            else:
                line0 += r"&--&--"
            lines.append(line0 + r"\\")
        if e == 1:
            lines.append(r"\midrule")
    (tab / "delayed.tex").write_text("\n".join(lines + [r"\bottomrule\end{tabular*}"]))
    text = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule",
        r"Source&$\eps$&Clip (\%)&Recall (\%)&False&Windows\\\midrule",
    ]
    for row in a.itertuples():
        text.append(
            labels[row.scene]
            + ("&%d&%.2f&%.2f&%d&%d" % (row.eps, row.clip, row.recall, row.bad, row.windows))
            + r"\\"
        )
    (tab / "delayed_alerts.tex").write_text("\n".join(text + [r"\bottomrule\end{tabular*}"]))


if __name__ == "__main__":
    analyze(sys.argv[1:] or sites)
