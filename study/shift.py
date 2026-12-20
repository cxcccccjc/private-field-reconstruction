"""Post-design stress tests. No change to the public generator or learners."""

import channels as ch, signed as sg, context as ct
from ablate import intervention
from analysis import *


def run(s):
    public = get(s, "public")
    x = get(s, "primary")
    ix = np.where(x["eps"] == 1)[0]
    low = {k: v[ix] for k, v in x.items()}
    base = ch.draw_records
    bank = dict(np.load(result / f"{s}_moments.npz"))
    summaries = []
    limits = [v.reshape(-1, 1, 1) for v in scale(s, x)]

    def grr(x, i, ev):
        N = int(x["ng"][i].sum())
        g = np.random.default_rng(int(x["codec_seed"][i]) + 321)
        out = np.zeros_like(x["counts"][i])
        lam = np.expm1(1) / (np.exp(1) + 9)
        for c, t in np.ndindex(out.shape[:2]):
            for j, h in enumerate(np.split(g.permutation(N), 2)):
                u = ev["u"][c, t, h]
                use = ev["A"][c, t, h]
                k = np.where(use, np.searchsorted(edges[j, 1:-1], u, side="right"), 4)
                r = (
                    np.clip(
                        (ev["y"][c, t, h] - np.interp(u, grid, x["mu"][i, c, t]))
                        / x["rad"][i, c, t, j],
                        -1,
                        1,
                    )
                    * use
                )
                v = 2 * k + (g.random(len(h)) >= (1 + r) / 2)
                z = np.where(g.random(len(h)) < lam, v, g.integers(0, 10, len(h)))
                out[c, t, j] = np.bincount(z, minlength=10)
        return out

    for mode in ["high", "gap", "noise"]:
        case = {}
        for i in ix:
            F = x["truth"][i]
            rs = int(x["record_seed"][i])
            N = int(x["ng"][i].sum())
            r = base(F, rs, N)
            rng = np.random.default_rng(np.random.SeedSequence([rs, 30301]))
            if mode == "high":
                # Activity depends on the measured value relative to the within-window mean.
                d = r["y"] - F.mean(-1, keepdims=True)
                r["A"] = rng.random(d.shape) < np.where(d > 0, 0.9, 0.3)
            if mode == "gap":
                # Half-open middle third is never sampled.
                r["A"] &= (r["u"] < 1 / 3) | (r["u"] >= 2 / 3)
            if mode == "noise":
                r["y"] = np.clip(r["y"] + 0.10 * rng.standard_normal(r["y"].shape), *limits)
            case[rs] = r
            x["counts"][i] = grr(x, i, r)

        def modified(F, rs, *args):
            return case[rs]

        ch.draw_records = modified
        for i in ix:
            bank["target"][:, i] = ch.acquire(x, i)
        ch.draw_records = base
        preds = {
            k: aligned(s, x, public, bank, j)[0][ix] for j, k in enumerate(["OUE", "HR", "Subset"])
        }
        for j, k in [("unrestricted", "Both"), ("full", "field")]:
            with intervention(j):

                def get_counts(s, y, d, phase):
                    if phase == "public":
                        return np.stack(
                            [
                                sg.acquire_d(y, i, d)
                                for i in range(len(y["seed"]))
                                if y["eps"][i] == 1
                            ]
                        )
                    sg.draw_records = modified
                    return np.stack([sg.acquire_d(y, i, d) for i in range(len(y["seed"]))])

                ct.measure = get_counts
                pub = {k: v[public["eps"] == 1] for k, v in public.items()}
                preds[k] = ct.calibrate(s, pub, low, 3, 1)[0]
        d = pd.concat([rows(s, low, k, v) for k, v in preds.items()]).assign(stress=mode)
        summaries.append(d)
        print(s, mode, d.groupby("method").rmse.mean().round(5).to_dict(), flush=True)
    pd.concat(summaries).to_csv(result / f"{s}_shift.csv", index=False)


if __name__ == "__main__":
    for s in sys.argv[1:] or primary:
        run(s)
