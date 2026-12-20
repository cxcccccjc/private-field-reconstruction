"""Secondary calibration study. Fresh draws on both splits, never cached. Use identical readouts for both budgets."""

from ue_pair import *
from ablate import intervention


def redraw(s, a, phase, rep):
    if rep:
        a = {k: w[a["eps"] == 1] for k, w in a.items()}
    root = np.random.SeedSequence([240119 + rep, scenes.index(s), int(phase == "target")])
    pair = root.generate_state(2 * len(a["eps"])).reshape(-1, 2)
    a["record_seed"], a["codec_seed"] = pair.T
    for i in range(len(a["eps"])):
        U = a["truth"][i]
        mu = a["mu"][i]
        n = int(a["ng"][i].sum())
        c = int(a["cond"][i])
        e = float(a["eps"][i])
        rs, cs = map(int, pair[i])
        d = draw_records(U, rs, n, 0.2 if c == 4 else 0.6, 0.05 if c == 5 else 0.0)
        g = np.random.default_rng(cs + 321)
        lam = np.expm1(e) / (10 + np.expm1(e))
        for z, t in np.ndindex(U.shape[:2]):
            for j, idx in enumerate(np.split(g.permutation(n), 2)):
                v = d["u"][z, t, idx]
                use = d["A"][z, t, idx]
                bad = d["bad"][z, idx]
                key = np.where(use, np.searchsorted(edges[j, 1:-1], v, side="right"), 4)
                r = (
                    np.clip(
                        (d["y"][z, t, idx] - np.interp(v, grid, mu[z, t])) / a["rad"][i, z, t, j],
                        -1,
                        1,
                    )
                    * use
                )
                latent = 2 * key + (g.random(len(idx)) >= (1 + r) / 2)
                code = np.where(g.random(len(idx)) < lam, latent, g.integers(0, 10, len(idx)))
                code[bad] = 6
                a["counts"][i, z, t, j] = np.bincount(code, minlength=10)
    return a


def replay(s, rep):
    a, x = [redraw(s, packet(s, k), k, rep) for k in ("public", "target")]
    assert len(
        set(np.r_[a["record_seed"], x["record_seed"], a["codec_seed"], x["codec_seed"]])
    ) == 2 * (len(a["seed"]) + len(x["seed"]))
    samples = {
        k: np.stack([obtain(y, i, s) for i in range(len(y["eps"]))], axis=1)
        for k, y in [("public", a), ("primary", x)]
    }
    log = {}
    sc = []
    for e in [1] if rep else [1, 4]:
        u, v = [{k: w[y["eps"] == e] for k, w in y.items()} for y in [a, x]]
        for name in ["field", "unrestricted", "UE-M", "UE-W"]:
            with intervention(name if name == "unrestricted" and e == 1 else "full"):
                if "UE" in name:
                    idx = ["UE-M", "UE-W"].index(name)
                    ct.measure = lambda s, y, d, phase: samples[phase][idx][
                        (a if phase == "public" else x)["eps"] == e
                    ]
                    ct.forward = lambda cs, R, mu, E, d, e: inverse(cs, R, mu, E, d, e, idx)
                else:
                    ct.measure = (
                        lambda s, y, d, phase: np.stack(
                            [sg.acquire_d(y, i, d) for i in range(len(y["eps"]))]
                        )
                        if d == 3
                        else y["counts"]
                    )
                pred, _, _, z = ct.calibrate(s, u, v, 3 if e == 1 else 1, e)
                log[str(e) + name] = z
                sc.append(rows(s, v, name, pred))
    df = pd.concat(sc).assign(rep=rep)
    df.to_csv(result / f"{s}_independent{rep}.csv", index=False)
    (result / f"{s}_independent{rep}.json").write_text(json.dumps(log))
    print(s, df.groupby(["eps", "method"]).rmse.mean(), flush=True)


if __name__ == "__main__":
    import subprocess

    if sys.argv[1:]:
        for r in range(12):
            if not (result / f"{sys.argv[1]}_independent{r}.csv").exists():
                replay(sys.argv[1], r)
    else:
        processes = [subprocess.Popen([sys.executable, __file__, s]) for s in primary]
        assert all(z.wait() == 0 for z in processes)
