"""Independent numerical check of the public loss in the delayed-reference supplement.
Run after the optional delayed-reference download and training, before discarding its temporary inputs.
No target episodes enter this calculation.
"""

from pathlib import Path
import csv, json
import numpy as np
from delay import Batch, law, sites, store, channels


def check(s):
    b = Batch(s, "public")
    observed = b.y - b.M
    learned = np.load(store / (s + "_readout.npz"))
    cfg = json.loads((store / (s + "_choice.json")).read_text())
    schedules = [b.schedule(i, 0) for i in range(b.B)]
    for policy in cfg:
        name = policy["method"]
        if name not in channels:
            continue
        e = policy["eps"]
        _, P, D, _ = law(e, name)
        w = learned[str(e) + "_" + name]
        # Compute moments with a separate loop over actual events, independent of the histogram code.
        C = np.zeros((b.B, 8, 16, 16))
        X = np.zeros((b.B, 8, 61))
        X[:, :, 0] = 1
        X[:, :, 1:9] = b.M
        X[:, :, 9:13] = b.cal
        for r, sched in enumerate(schedules):
            for j, (key, z) in enumerate(sched):
                t, g = divmod(j, 2)
                v = (z / policy["scale"]).clip(-1, 1)
                n = len(key)
                mass = np.eye(5)[key, :4]
                M = np.column_stack([v[:, None] * mass, mass])
                X[r, t, 13 + 8 * g : 21 + 8 * g] = M.mean(0)
                # Sum exact probabilities separately for each latent sign and key.
                q = np.bincount(2 * key, weights=(1 + v) / 2, minlength=10)
                q += np.bincount(2 * key + 1, weights=(1 - v) / 2, minlength=10)
                p_out = q @ P
                U = D.T @ (D * p_out[:, None]) - M.T @ M
                C[r, t, g * 8 : (g + 1) * 8, g * 8 : (g + 1) * 8] = U / (n * n)
        X[:, 1:, 29:45] = X[:, :-1, 13:29]
        X[:, :-1, 45:61] = X[:, 1:, 13:29]
        # Independent normal equations, excluding one complete episode per fold.
        G = np.transpose(X, (0, 2, 1)) @ X
        for j, V in enumerate((C.sum(1), C[:, :-1].sum(1), C[:, 1:].sum(1))):
            k = 13 + 16 * j
            G[:, k : k + 16, k : k + 16] += V
        J = X.transpose(0, 2, 1) @ observed
        losses = []
        for omit in range(b.B + 1):
            keep = np.arange(b.B) != omit
            W = np.zeros_like(w)
            for width, penalty, weight in [
                (29, policy["ridge1"], 1 - policy["alpha"]),
                (61, policy["ridge2"], policy["alpha"]),
            ]:
                A = G[keep, :width, :width].sum(0)
                A[1:, 1:] += np.eye(width - 1) * 8 * keep.sum() * penalty
                W[:width] += weight * np.linalg.lstsq(A, J[keep, :width].sum(0), rcond=1.0e-10)[0]
            if omit == b.B:
                coef_delta = abs(W - w).max()
                np.testing.assert_allclose(W, w, atol=1e-6, rtol=1e-6)
            else:
                d = observed[omit] - X[omit] @ W
                loss = (d * d).sum()
                for m, k in [(C[omit], 13), (C[omit, :-1], 29), (C[omit, 1:], 45)]:
                    A = W[k : k + 16]
                    loss += sum(np.trace(A.T @ v @ A) for v in m)
                losses.append(loss / 64)
        risk = np.mean(losses)
        np.testing.assert_allclose(risk, policy["loss"], atol=1e-10, rtol=1e-10)
        yield dict(
            source=s,
            eps=e,
            channel=name,
            folds=len(losses),
            loss=risk,
            loss_discrepancy=abs(risk - policy["loss"]),
            max_coefficient_discrepancy=coef_delta,
        )


if __name__ == "__main__":
    rows = [row for s in sites for row in check(s)]
    assert len(rows) == 18
    with (store / "checked_calibration.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print("Checked", sum(x["folds"] for x in rows), "held-out public folds")
    for k in ["loss_discrepancy", "max_coefficient_discrepancy"]:
        print(k, max(x[k] for x in rows))
