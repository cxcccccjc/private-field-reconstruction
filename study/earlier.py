"""Prepare persistence calibration without using any target measurements."""

from singleton import *

for s in primary:
    dd, bank = source(s)
    y = dd["y"]

    def errors(cal):
        return np.array([(y[t : t + 8] - y[t - 1]).transpose(1, 0, 2) for t in cal])

    te, ve = dd["te"], dd["ve"]
    e25 = errors(np.unique(np.linspace(te + 1, ve - 9, 25, dtype=int)))
    e18 = errors(np.arange(te + 8, (te + ve) // 2 - 8, 8))
    R = np.maximum(np.quantile(abs(e25), 0.9, axis=(0, 3)), 0.15)
    np.savez_compressed(
        data / f"{s}_last.npz",
        errors=e18,
        R=R,
        **{r: y[get(s, r)["start"] - 1] for r in ["public", "primary"]},
    )
