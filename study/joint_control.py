"""A stronger direct inverse at epsilon four. The signed single-key count vector is sufficient."""

from field import *


def packet(s, phase):
    if s != "bike":
        return get(s, "public" if phase == "public" else "primary")
    files = [dict(np.load(path)) for path in sorted((p / "bike").glob(phase + "_*.npz"))]
    return {k: np.stack([v[k] for v in files]) for k in files[0]}


def decode(y):
    n = y["ng"][:, None, None, :, None, None]
    f = y["counts"].reshape(*y["counts"].shape[:-1], 5, 2) / n
    lam = (np.exp(y["eps"]) - 1) / (np.exp(y["eps"]) + 9)
    lam = lam[:, None, None, None, None]
    V = (f[..., :4, 0] - f[..., :4, 1]) / lam
    M = (f[..., :4, :].sum(-1) - (1 - lam) / 5) / lam
    z = np.concatenate([V, M], axis=-1).reshape(*V.shape[:3], 16)
    return z


def full():
    data1 = []
    selection = {}
    for s in scenes + ["bike"]:
        a, x = packet(s, "public"), packet(s, "target")
        pred, selection[s] = aligned(s, x, a, {"public": [decode(a)], "target": [decode(x)]}, 0)
        df = rows(s, x, "joint", pred)
        v = rows(s, x, "field", x["our"])
        merged = pd.concat([v, df])
        data1.append(merged[merged.eps == 4])
    df = pd.concat(data1)
    print(df.groupby(["scene", "method"])[["rmse", "mae"]].mean().round(5))
    df.to_csv(result / "joint_readout.csv", index=False)
    (result / "joint_features.json").write_text(json.dumps(selection))


if __name__ == "__main__":
    full()
