"""One-site PCFR example using synthetic observations and a public forecast.

The public calibration episodes and evaluation episodes use independent draws.
Only the simulator sees individual sensing events. The supplied forecast is
analytic so the example needs neither model weights nor an external dataset.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))

import context
import exact
import signed


def make_cases(rng, episodes, offset, history):
    """Return arrays with episode, site, window and query dimensions."""
    shape = (episodes, 1, 8, 8)
    phase = rng.uniform(0, 2 * np.pi, size=(episodes, 1, 1, 1))
    nodes = np.linspace(0, 1, 8)
    t = np.arange(8)[:, None] + nodes
    forecast = 0.5 * np.sin(t * np.pi / 4 + phase)
    residual = rng.normal(0, 0.22, size=(*shape[:-1], 1))
    truth = forecast + residual + 0.18 * np.sin(2 * np.pi * nodes + phase)
    return {
        "truth": truth,
        "mu": forecast,
        "rad": np.ones((episodes, 1, 8, 2)),
        "errors": np.broadcast_to(history, (episodes, *history.shape)),
        "block": np.arange(offset, offset + episodes),
        "seed": rng.integers(1, 2**30, size=episodes),
        "cond": np.full(episodes, 3),
        "eps": np.ones(episodes),
        "ng": np.full((episodes, 2), 1024),
        "counts": np.zeros((episodes, 1, 8, 2, 10), dtype=int),
        "lo": np.full(episodes, -2.0),
        "hi": np.full(episodes, 2.0),
    }


def reconstruct(seed=1729):
    rng = np.random.default_rng(seed)
    history = rng.normal(0, 0.22, size=(18, 1, 8, 1)) + rng.normal(0, 0.12, size=(18, 1, 8, 8))
    public = make_cases(rng, 8, 0, history)
    target = make_cases(rng, 2, 8, history)
    d = signed.optimal(1)
    histograms = {}
    for phase, cases in (("public", public), ("primary", target)):
        histograms[phase] = np.stack(
            [signed.acquire_d(cases, i, d) for i in range(len(cases["block"]))]
        )
    # Remove the target observations before either server operation.
    truth = target.pop("truth")
    estimate, _, _, fit = context.calibrate(
        "demo", public, target, d, epsilon=1, counts_by_phase=histograms
    )
    counts = histograms["primary"]
    bounds = exact.cp(counts.reshape(-1, 2, 10), d, 1, 2048, 0)
    return estimate, truth, fit, bounds, counts


if __name__ == "__main__":
    estimate, truth, fit, bounds, counts = reconstruct()
    print("Keys per report:", signed.optimal(1))
    print("Public calibration weight:", round(float(fit["weight"]), 5))
    print("First window:", np.round(estimate[0, 0, 0], 4))
    print("Synthetic RMSE:", round(float(np.sqrt(np.mean((estimate - truth) ** 2))), 6))
    print("Site-windows with a positive lower bound:", int((bounds > 0).any(axis=(1, 2)).sum()))
