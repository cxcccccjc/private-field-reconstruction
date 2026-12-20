"""Compare all endpoints under fixed constraints, plus the strongest readout controls."""

from context import *
import hashlib

scenes = primary + new + ["ett"]


def namedir(s):
    return p.parent / ("extra" if s == "ett" else "external")


def aligned(s, x, a, F, k):
    tgt = np.zeros_like(x["mu"])
    logs = []
    for e in (1, 4):
        pub = a["eps"] == e
        target = x["eps"] == e
        opt = []
        y = a["truth"][pub]
        block = a["block"][pub]
        R = a["rad"][pub, :, :, :1]
        M = a["mu"][pub]
        lo, hi = [np.broadcast_to(v, a["mu"].shape)[pub] for v in scale(s, a)]
        for j in range(3):
            X, Z = features(F["public"][k][pub], M, R, j)
            D = (y - Z) / R
            X1, Z1 = features(
                F["target"][k][target], x["mu"][target], x["rad"][target, :, :, :1], j
            )

            def train(x, y, h):
                x = x.reshape(-1, x.shape[-1])
                y = y.reshape(-1, 8)
                xm, ym = x.mean(0), y.mean(0)
                return (
                    xm,
                    ym,
                    np.linalg.solve(
                        (x - xm).T @ (x - xm) + len(x) * h * np.eye(len(xm)), (x - xm).T @ (y - ym)
                    ),
                )

            for g in grid_reg:
                v = np.zeros_like(M)
                for z in np.unique(block):
                    keep = block != z
                    v[~keep] = apply(X[~keep], Z[~keep], R[~keep], train(X[keep], D[keep], g))
                cv = metrics(np.clip(v, lo, hi), y)["rmse"].mean()
                fit = apply(X1, Z1, x["rad"][target, :, :, :1], train(X, D, g))
                opt.append((cv, j, g, fit))
        cv, j, g, tgt[target] = min(opt, key=lambda u: u[0])
        logs.append((e, cv, j, g))
    return np.clip(tgt, *scale(s, x)), logs


def final(s, x):
    low = x["eps"] == 1
    v = np.load(result / f"{s}_context.npz")
    answer = {}
    for k, src in [("field", "our"), ("model", "Base"), ("aux", "Auxiliary")]:
        pred = x[src].copy()
        pred[low] = v[k]
        answer[k] = pred
    answer["equal"] = 0.5 * (answer["model"] + answer["aux"])
    return answer


def write(s, neural=True):
    a = get(s, "public")
    x = get(s, "primary")
    methods = final(s, x)
    for k in ["our", "GLS", "Scalar-D10", "mu", "Persistence", "Public bias"]:
        methods[k] = x[k]
    W = np.load(result / f"{s}_moments.npz")
    log = {}
    for i, k in enumerate(["OUE", "HR", "Subset", "GRR ridge"]):
        methods[k], log[k] = aligned(s, x, a, W, i)
    (result / f"{s}_aligned.json").write_text(json.dumps(log))
    if s not in primary and neural:
        paths = [namedir(s) / "authors" / (str(k) + ".npz") for k in x["case"]]
        for k in ["TIME-DMF", "TTDI"]:
            methods[k] = np.stack([np.load(f)[k] for f in paths])
    df = pd.concat([rows(s, x, k, v) for k, v in methods.items()])
    df.to_csv(result / f"{s}_final.csv.gz", index=False)
    print(s, df.groupby("method").rmse.mean().round(5).to_dict(), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or scenes:
        write(s)
