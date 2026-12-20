"""Fixed point-estimation trials. No target labels enter infer() or the certificate."""

from pathlib import Path
import sys, json
import numpy as np, pandas as pd

p = Path(__file__).resolve().parent
data = p / "data"
result = p / "results"
result.mkdir(exist_ok=True)
primary = ["metro", "beijing", "occupancy"]
new = ["jena", "power"]


def get(s, phase):
    if s in primary:
        return dict(np.load(data / f"{phase}_{s}.npz"))
    else:
        batch = []
        for f in sorted(
            (
                p.parent
                / ("extra" if s == "ett" else "external")
                / ("target" if phase == "primary" else phase)
            ).glob(s + "_*.npz")
        ):
            r = dict(np.load(f))
            key, j, b, e = f.stem.split("_")
            r.update(cond=0 if int(e) == 4 else 3, seed=int(j), eps=float(e), block=int(b))
            batch.append(r)
        assert len(batch) == (128 if phase == "primary" else 48), (s, phase, len(batch))
        return {k: np.stack([r[k] for r in batch]) for k in batch[0]}


def scale(s, y):
    if s in primary:
        lim = json.loads((data / "scaling.json").read_text())[s]
        return (np.array(lim[k]).reshape(1, -1, 1, 1) for k in ["lo", "hi"])
    return (y[k].reshape(len(y["seed"]), -1, 1, 1) for k in ["lo", "hi"])


def fit(public, e):
    f = public["eps"] == e
    err = public["Base"][f] - public["truth"][f]
    d = public["Auxiliary"][f] - public["Base"][f]

    def weight(x, z):
        reg = (z * z).mean() + 0.05 * (x * x).mean()
        return np.clip(-np.mean(x * z) / max(1e-14, reg), 0, 1)

    wb = weight(err, d)
    em, dm = err.mean(-1, keepdims=True), d.mean(-1, keepdims=True)
    level = weight(em, dm)
    shape = weight(err - em, d - dm)
    return [wb, level, shape]


def infer(base, aux, weights, lo, hi):
    z = aux - base
    w, wl, ws = np.asarray(weights).T[:, :, None, None, None]
    m = z.mean(-1, keepdims=True)
    return {
        k: np.clip(v, lo, hi)
        for k, v in {
            "local": base + w * z,
            "separate": base + wl * m + ws * (z - m),
            "equal": base + 0.5 * z,
        }.items()
    }


def metrics(yhat, y):
    x = yhat - y
    rms = lambda z: np.sqrt(np.mean(z**2, axis=(1, 2, 3)))
    return dict(
        rmse=rms(x),
        mae=np.mean(abs(x), axis=(1, 2, 3)),
        shape=rms(x - x.mean(-1, keepdims=True)),
        diff=rms(np.diff(x, axis=-1)),
        q95=np.quantile(abs(x), 0.95, axis=(1, 2, 3)),
        mse=rms(x) ** 2,
    )


def rows(s, x, name, pred):
    return pd.DataFrame(
        dict(
            scene=s,
            method=name,
            **{k: x[k] for k in ["seed", "block", "eps", "cond"]},
            **metrics(pred, x["truth"]),
        )
    )


def trials(s):
    a = get(s, "public")
    x = get(s, "primary")
    W = {e: fit(a, e) for e in (1, 4)}
    print(s, W)
    pred = infer(x["Base"], x["Auxiliary"], [W[e] for e in x["eps"]], *scale(s, x))
    for k in ["Base", "Auxiliary", "our", "GLS", "Scalar-D10", "Persistence", "Public bias", "mu"]:
        if k in x:
            pred[k] = x[k]
    if s in primary:
        print("blend max dev", abs(pred["local"] - pred["our"]).max())
    df = pd.concat([rows(s, x, k, v) for k, v in pred.items()])
    print(df.groupby("method")[["rmse", "mae", "shape", "mse"]].mean().round(5).to_string())
    df.to_csv(result / f"{s}_endpoints.csv.gz", index=False)
    (result / f"{s}_weights.json").write_text(json.dumps(W))


if __name__ == "__main__":
    for s in sys.argv[1:] or primary:
        trials(s)
