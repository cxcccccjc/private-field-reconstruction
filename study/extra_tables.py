from tables import header, tab, result, pd


def trip_table():
    v = pd.read_csv(result / "trips.csv").groupby(["method", "eps"])[["rmse", "mae"]].mean()
    L = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        header([r"$\eps=1$", r"$\eps=4$"], "NRMSE & MAE", "Readout"),
        r"\midrule",
    ]
    for k, name in [
        ("forecast", "Forecast"),
        ("UE-M", "PCKV-UE"),
        ("UE-W", "Weighted UE"),
        ("unrestricted", "Subset with both fits"),
        ("field", "PCFR"),
        ("mean-event", "Common hourly value"),
    ]:
        if k == "mean-event":
            L.append(r"\midrule")
        L.append(
            name
            + "".join("&%.4f" % v.loc[(k, e), col] for e in [1, 4] for col in ["rmse", "mae"])
            + r"\\"
        )
    (tab / "trip.tex").write_text("\n".join(L + [r"\bottomrule\end{tabular*}"]))


if __name__ == "__main__":
    trip_table()
