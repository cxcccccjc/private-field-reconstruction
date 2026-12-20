"""Small NumPy replay of the original event simulator. Evaluation only."""

import numpy as np


def draw_records(truth, record_seed, N=2048, rho=0.6, alpha=0.0):
    """Return synthetic latent records. Server-side algorithms must not see them."""
    C, T, Q = truth.shape
    rng = np.random.default_rng(int(record_seed))
    rho_i = np.clip(rho * (0.6 + 0.8 * rng.random((C, N))), 0.01, 0.98)
    a = np.array([0.1, 0.2, 0.3, 0.4])[None, None, :] * np.exp(
        0.4 * rng.normal(size=(C, N, 1)) * np.array([-1.5, -0.5, 0.5, 1.5])[None, None, :]
    )
    a /= a.sum(axis=-1, keepdims=True)
    A = rng.random((C, T, N)) < rho_i[:, None, :]
    u = np.empty((C, T, N))
    y = np.empty_like(u)
    for c in range(C):
        component = (rng.random((T, N, 1)) > np.cumsum(a[c], axis=-1)[None, :, :]).sum(axis=-1)
        u[c] = rng.beta(component + 1, 4 - component)
        for t in range(T):
            y[c, t] = np.interp(u[c, t], np.linspace(0, 1, Q), truth[c, t])
    bad = np.zeros((C, N), dtype=bool)
    for c in range(C):
        bad[c, rng.choice(N, int(N * alpha), replace=False)] = True
    return dict(A=A, u=u, y=y, bad=bad, a=a, rho_i=rho_i)


def replay(packet):
    return draw_records(packet["truth"], packet["record_seed"], int(packet["ng"].sum()))
