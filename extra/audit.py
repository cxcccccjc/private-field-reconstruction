"""Recompute release counts, within-case metrics and fold checks without a neural runtime."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from records import replay

HERE = Path(__file__).resolve().parent
BASIC = ["mu", "Public bias", "Persistence", "Base", "Auxiliary", "our", "GLS", "Scalar-D10"]
AUTHORS = ["TIME-DMF", "TTDI"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z}


def write_csv(rows, path):
    with path.open("w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def check_ledger():
    contract = read(HERE / "contract.json")
    author_control = read(HERE / "authors_contract.json")
    assert [r["case"] for r in contract["cases"] if r["phase"] == "target"] == author_control[
        "target_cases"
    ]
    for ledger in (contract, author_control):
        for rel, sha in ledger["sha256"].items():
            path = HERE / rel
            if not path.exists() and "/vendor/" in rel:
                assert sha in [r["sha256"] for r in read(HERE / "pinned_authors.json")]
                continue
            from source_checks import check_registered

            check_registered(path, sha)
    seeds = [r[k] for r in contract["cases"] for k in ("record_seed", "codec_seed", "fit_seed")]
    assert len(set(seeds)) == len(seeds)
    return contract


def folds(name):
    data = load(HERE / "data" / f"{name}.npz")
    import pandas as pd

    frame = pd.read_csv(HERE / "raw/ETTm1.csv", usecols=["date", "OT"], parse_dates=["date"])
    hr = dict(
        time_unix_s=frame["date"].astype("datetime64[s]").astype("int64").to_numpy(),
        value=frame["OT"].to_numpy(float),
    )
    s = read(HERE / "data" / f"{name}.json")
    M = len(hr["value"]) // 8
    y = hr["value"][: M * 8].reshape(M, 1, 8)
    complete = np.isfinite(y).all((1, 2))
    y = y[complete]
    np.testing.assert_array_equal(hr["time_unix_s"][: M * 8 : 8][complete], data["ts"])
    np.testing.assert_allclose(
        data["y"] * data["std"][None, :, None] + data["mean"][None, :, None],
        y,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_array_equal(data["mean"], y[: int(data["te"])].mean((0, 2)))
    np.testing.assert_array_equal(data["std"], y[: int(data["te"])].std((0, 2)))
    span = set()
    for phase, first, last in [
        ("error", data["te"], data["mid"]),
        ("public", data["mid"], data["ve"]),
        ("target", data["ve"], len(y)),
    ]:
        for t in s["starts"][phase]:
            assert first <= t - 8 and t + 8 <= last
            part = set(range(t - 8, t + 8))
            assert not span.intersection(part)
            assert np.all(np.diff(data["ts"][t - 8 : t + 8]) == 8 * 900)
            span |= part
    return data


def verify_counts(z):
    run = replay(z)
    u, activity, values = run["u"], run["A"], run["y"]
    rng = np.random.default_rng(int(z["codec_seed"]) + 321)
    n = int(z["ng"].sum())
    assert n == 2048
    eps = int(z["epsilon"])
    weight = (np.exp(eps) - 1) / (np.exp(eps) + 9)
    cuts = [np.asarray([0.25, 0.5, 0.75]), np.asarray([0.125, 0.375, 0.625])]
    assert z["counts"].shape == (1, 8, 2, 10)
    assert (z["counts"].sum(-1) == z["ng"]).all()
    for t in range(8):
        groups = np.split(rng.permutation(n), [n // 2])
        for view, idx in enumerate(groups):
            tt = u[0, t, idx]
            keys = np.searchsorted(cuts[view], tt, side="right")
            active = activity[0, t, idx]
            keys[~active] = 4
            centers = np.interp(tt, np.linspace(0, 1, 8), z["mu"][0, t])
            raw = (values[0, t, idx] - centers) / z["R"][0, t]
            assert active.sum() == z["active_events"][0, t, view]
            assert ((abs(raw) >= 1) & active).sum() == z["saturated_events"][0, t, view]
            rr = np.clip(raw, -1, 1) * active
            latent = 2 * keys + (rng.random(len(idx)) >= (1 + rr) / 2)
            keep = rng.random(len(idx)) < weight
            zz = np.where(keep, latent, rng.integers(0, 10, len(idx)))
            np.testing.assert_array_equal(np.bincount(zz, minlength=10), z["counts"][0, t, view])


def metrics(y, ref, std):
    e = y - ref
    nrmse = np.sqrt((e**2).mean())
    return dict(
        nrmse=nrmse,
        mae=abs(e).mean(),
        mse=(e**2).mean(),
        physical_rmse=nrmse * float(std[0]),
        shape_rmse=np.sqrt(((e - e.mean(-1, keepdims=True)) ** 2).mean()),
        increment_rmse=np.sqrt((np.diff(e, axis=-1) ** 2).mean()),
    )


def run(include_authors=True, skip_counts=False):
    contract = check_ledger()
    data = {s: folds(s) for s in ("ett",)}
    rows = []
    hashes = []
    author_steps = 0
    for r in contract["cases"]:
        name, tag, phase, eps, t = (r[k] for k in ("scene", "case", "phase", "epsilon", "start"))
        path = HERE / phase / f"{tag}.npz"
        z = load(path)
        d = data[name]
        for k, v in r.items():
            assert z[k].item() == v, (k, v, z[k])
        np.testing.assert_array_equal(z["truth"], d["y"][t : t + 8].transpose(1, 0, 2))
        np.testing.assert_array_equal(z["history"], d["y"][t - 8 : t])
        np.testing.assert_array_equal(z["timestamps"], d["ts"][t - 8 : t + 8])
        assert z["ng"].tolist() == [1024, 1024] and z["views"].tolist() == [0, 1]
        assert z["weight"] == contract["policies"][str(eps)]["primary"]["weight"]
        np.testing.assert_allclose(
            z["our"], z["Base"] + z["weight"] * (z["Auxiliary"] - z["Base"]), atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            z["R"], np.maximum(0.15, np.quantile(abs(z["errors"]), 0.9, axis=(0, 3)))
        )
        np.testing.assert_allclose(
            z["pvar"], np.maximum(0.03, np.mean(z["errors"] ** 2, axis=(0, 3)))
        )
        np.testing.assert_array_equal(z["Persistence"], np.full((1, 8, 8), d["y"][t - 1, 0, -1]))
        assert z["gls_value"] <= z["gls_start"] + 1e-8
        if not skip_counts:
            verify_counts(z)
        hashes.append(dict(path=path.relative_to(HERE).as_posix(), sha256=digest(path)))
        names = list(BASIC)
        if include_authors and phase == "target":
            obs = HERE / "authors" / path.name
            z.update(load(obs))
            hashes.append(dict(path=obs.relative_to(HERE).as_posix(), sha256=digest(obs)))
            for model in AUTHORS:
                loss = z[model + "_loss"]
                assert loss.shape == (1500,) and np.isfinite(loss).all()
                assert z[model + "_parameters"] == {"TTDI": 42080, "TIME-DMF": 4344}[model]
                author_steps += len(loss)
            names += AUTHORS
        for method in names:
            pred = z[method]
            assert pred.shape == (1, 8, 8) and np.isfinite(pred).all()
            assert (pred >= z["lo"][0]).all() and (pred <= z["hi"][0]).all()
            rows.append(
                dict(
                    case=tag,
                    scene=name,
                    phase=phase,
                    epsilon=eps,
                    block=r["block"],
                    seed=r["seed"],
                    method=method,
                    **metrics(pred, z["truth"], z["std"]),
                )
            )
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("scene", "phase", "epsilon", "method"))].append(row)
    summary = []
    for (scene, phase, eps, method), v in groups.items():
        assert len(v) == (64 if phase == "target" else 24)
        summary.append(
            dict(
                scene=scene,
                phase=phase,
                epsilon=eps,
                method=method,
                blocks=len(set(r["block"] for r in v)),
                cases=len(v),
                **{
                    k: float(np.mean([r[k] for r in v]))
                    for k in (
                        "nrmse",
                        "mae",
                        "mse",
                        "physical_rmse",
                        "shape_rmse",
                        "increment_rmse",
                    )
                },
            )
        )
    out = HERE / ("verification" if include_authors else "core_check")
    out.mkdir(exist_ok=True)
    write_csv(rows, out / "metrics.csv")
    write_csv(summary, out / "means.csv")
    write_csv(hashes, out / "file_hashes.csv")
    audit = dict(
        protocol_sha256=digest(HERE / "contract.json"),
        authors_protocol_sha256=digest(HERE / "authors_contract.json"),
        packet_files=len(contract["cases"]),
        author_files=len(hashes) - len(contract["cases"]),
        scalar_or_vector_metric_rows=len(rows),
        author_optimizer_steps=author_steps,
        counts_replayed=not skip_counts,
        history_and_time_separation=True,
        unique_seeds=True,
        finite_predictions=True,
        bounded_outputs=True,
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--skip-counts", action="store_true")
    args = parser.parse_args()
    run(not args.core_only, args.skip_counts)
