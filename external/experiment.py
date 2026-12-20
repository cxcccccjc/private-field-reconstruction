"""Independent source transfer. Run from this directory after prepare.py."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import importlib.metadata

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "engine"
sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(ENGINE / "work/comprehensive_completion_20261016"))
import completion_env as env
import residual_prior
from records import draw_records

np, torch, dp = env.np, env.torch, env.rt.s.dp
torch.set_num_threads(1)
SC = "metro"
residual_prior.install_for_scene(SC)
assert dp.TimePrior is residual_prior.BaseTimePrior
SETS = ["power", "jena"]
SEEDS = [401, 409]
EPS = [1, 4]
N = 2048
STEPS = 450
DATA = HERE / "data"
MODELS = HERE / "models"
CONTRACT = HERE / "contract.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, default=env.p.json_default, allow_nan=False), encoding="utf8"
    )
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z}


def dataset(name):
    d = load(DATA / f"{name}.npz")
    for k in ("te", "mid", "ve"):
        d[k] = int(d[k])
    return dict(d, name=SC)


def plans():
    for name in SETS:
        cohort = SETS.index(name)
        meta = read(DATA / f"{name}.json")
        for phase in ["public", "target"]:
            for seed in SEEDS:
                for block, start in enumerate(meta["starts"][phase]):
                    for eps in EPS:
                        ss = np.random.SeedSequence(
                            [90137, cohort, int(phase == "target"), seed, block, eps]
                        )
                        es, cs, fs = [int(z) for z in ss.generate_state(3)]
                        yield dict(
                            scene=name,
                            phase=phase,
                            seed=seed,
                            block=block,
                            epsilon=eps,
                            start=start,
                            record_seed=es,
                            codec_seed=cs,
                            fit_seed=fs,
                            case=f"{name}_{seed}_{block}_{eps}",
                        )


def manifest():
    rows = list(plans())
    keys = [r[k] for r in rows for k in ("record_seed", "codec_seed", "fit_seed")]
    assert len(keys) == len(set(keys))
    return rows


def register():
    path = HERE / "manifest.csv"
    data = manifest()
    if CONTRACT.exists():
        assert data == read(CONTRACT)["cases"]
        return
    assert not list((HERE / "target").glob("*.npz"))
    assert not list((HERE / "public").glob("*.npz"))
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)
    files = [p for p in ENGINE.rglob("*") if p.is_file() and p.suffix in (".py", ".json")]
    files += [p for p in DATA.iterdir() if p.suffix in (".npz", ".json")]
    files += [HERE / "experiment.py", HERE / "prepare.py", HERE / "records.py", path]
    rule = env.rules()[SC]
    control = {
        str(ep): {k: rule[str(float(ep))][k] for k in ("primary", "GLS", "Scalar-D10")}
        for ep in EPS
    }
    payload = dict(
        registered=env.stamp(),
        evaluation="Same full-event task on two new measured channels. Simulation of cohorts, activity, fine times and reports. No access to target outcomes for configuration.",
        training="Frozen metro absolute-output TimePrior, 450 updates per source and seed. Only training windows enter updates. Training normalization.",
        chronology="Complete, nonoverlapping eight-hour windows. 60/10/10/20 chronological train/error-calibration/public/target. 64 h of contiguous history and 64 h of targets per disjoint block.",
        errors="Earliest eligible disjoint blocks thinned uniformly to at most 25. Public errors calibrate range, variance and regularization.",
        public="12 diagnostic and calibration blocks per source. None chooses the frozen metro branch, configuration or mixture.",
        target="32 blocks per source, two new seed pairs per block, two budgets. Distinct simulator and response seeds in every case.",
        metrics="Root mean square and mean absolute deviation across the 64 standardized queries, then mean across executions. Unit of independent temporal resampling is the block.",
        policy="Transfer all metro branch identities, weights, GLS and scalar configurations. No automatic context replacement. Use bounds of the measured variable.",
        controls="GLS and Scalar use identical D10. The public-only baselines are the neural prior, its public-error correction and the last pre-episode hourly value.",
        simulator=dict(N=N, rho=0.6, alpha=0, epsilon=EPS, root=90137),
        training_steps=STEPS,
        seeds=SEEDS,
        policies=control,
        cases=data,
        environment={
            k: importlib.metadata.version(k)
            for k in ("numpy", "scipy", "torch", "pandas", "einops")
        },
        sha256={p.relative_to(HERE).as_posix(): digest(p) for p in sorted(files)},
    )
    save(CONTRACT, payload)
    print("Frozen", len(data), "jobs", digest(CONTRACT), flush=True)


def check():
    c = read(CONTRACT)
    assert c["cases"] == manifest()
    for p, sha in c["sha256"].items():
        from source_checks import check_registered

        check_registered(HERE / p, sha)
    return c


def context(name, seed):
    return MODELS / f"{name}_{seed}"


def train(name, seed):
    d = dataset(name)
    meta = read(DATA / f"{name}.json")
    dest = context(name, seed)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "training.json").exists():
        assert digest(dest / "network.pt") == read(dest / "training.json")["network_sha256"]
        return
    # The helper's internal validation is diagnostic. Recompute all uncertainty
    # arrays on the less dense set of disjoint contiguous calibration blocks.
    tr = dict(d, ve=d["mid"])
    for k in ("y", "cal", "ts", "dt", "duration"):
        tr[k] = d[k][: d["mid"]]
    tic = time.perf_counter()
    net, _, _, info = dp.train(tr, seed=seed, steps=STEPS)
    torch.save(net.state_dict(), dest / "network.pt")
    rollouts = [dp.episode(tr, net, s) for s in meta["starts"]["error"]]
    errors = np.asarray([y - mu for y, mu in rollouts])
    R = np.maximum(0.15, np.quantile(abs(errors), 0.9, axis=(0, 3)))
    var = np.maximum(0.03, np.mean(errors**2, axis=(0, 3)))
    np.savez_compressed(
        dest / "calibration.npz",
        truth=np.asarray([x[0] for x in rollouts]),
        mu=np.asarray([x[1] for x in rollouts]),
        errors=errors,
        R=R,
        pvar=var,
    )
    save(
        dest / "training.json",
        dict(
            scene=name,
            seed=seed,
            network_sha256=digest(dest / "network.pt"),
            calibration_sha256=digest(dest / "calibration.npz"),
            steps=STEPS,
            training_loss=info["loss"],
            elapsed_s=time.perf_counter() - tic,
            history=d["te"],
            validation_end=d["mid"],
            number_of_error_blocks=len(errors),
        ),
    )
    print("Trained", name, seed, round(time.perf_counter() - tic, 2), "s", flush=True)


def load_assets(name, seed):
    folder = context(name, seed)
    info = read(folder / "training.json")
    assert digest(folder / "network.pt") == info["network_sha256"]
    assert digest(folder / "calibration.npz") == info["calibration_sha256"]
    net = dp.TimePrior(1)
    net.load_state_dict(torch.load(folder / "network.pt", map_location="cpu", weights_only=True))
    net.eval()
    cal = load(folder / "calibration.npz")
    return dataset(name), net, cal


def compute(case, assets, contract):
    t0 = time.perf_counter()
    name, seed, eps, start = (case[k] for k in ("scene", "seed", "epsilon", "start"))
    d, net, cal = assets
    world = dict(N=N, eps=float(eps), rho=0.6, alpha=0.0, attack="positive")
    cfg = contract["policies"][str(eps)]
    truth, mu = dp.episode(d, net, start)
    frozen = dict(mu=mu, R=cal["R"], errors=cal["errors"], pvar=cal["pvar"], lo=d["lo"], hi=d["hi"])
    rec = env.p.draw_records(truth, mu, d, world, case["record_seed"])
    replay = draw_records(truth, case["record_seed"])
    for k in rec:
        np.testing.assert_array_equal(replay[k], rec[k])
    packet, ev = env.p.GENERALIZED_ENCODE(
        rec, mu, d, frozen["R"], world, case["codec_seed"], "comp", "residual"
    )
    packet.update(frozen)
    si = env.complete_input(SC, packet)
    assert set(si) == {
        "counts",
        "mu",
        "rad",
        "centers",
        "ng",
        "views",
        "errors",
        "lo",
        "hi",
        "pvar",
    }
    t1 = time.perf_counter()
    base, _ = env.rt.s.base_fit(SC, si, float(eps), case["fit_seed"])
    t2 = time.perf_counter()
    preds, diag = env.solve(SC, si, float(eps), cfg, base, controls=True)
    t3 = time.perf_counter()
    preds["Persistence"] = env.persist_field(d, start, mu.shape)
    preds["Public bias"] = env.rt.bounded(mu + frozen["errors"].mean(0), si)
    assert all(v.shape == truth.shape and np.all(np.isfinite(v)) for v in preds.values())
    np.testing.assert_allclose(
        preds["our"],
        preds["Base"] + cfg["primary"]["weight"] * (preds["Auxiliary"] - preds["Base"]),
        rtol=1e-12,
        atol=1e-12,
    )
    for v in preds.values():
        assert (v >= d["lo"]).all() and (v <= d["hi"]).all()
    gls = next(v for k, v in diag.items() if k.startswith("GLS:"))
    values = dict(
        packet,
        **preds,
        **case,
        truth=truth,
        std=d["std"],
        mean=d["mean"],
        history=d["y"][start - 8 : start],
        calendar=d["cal"][start - 7 : start + 8],
        dt=d["dt"][start - 7 : start + 8],
        timestamps=d["ts"][start - 8 : start + 8],
        saturated_events=ev["saturated_events"],
        active_events=ev["active_events"],
        weight=cfg["primary"]["weight"],
        rho=world["rho"],
        alpha=world["alpha"],
        prefit_time=t1 - t0,
        base_time=t2 - t1,
        additional_fits_time=t3 - t2,
        gls_gradient=gls["normalized_gradient"],
        gls_value=gls["objective"],
        gls_origin=gls["origin"],
        gls_start=gls["initial_min_objective"],
    )
    return values


def run(phase, chunk, chunks):
    contract = check()
    cases = [x for x in contract["cases"] if x["phase"] == phase]
    dest = HERE / phase
    dest.mkdir(exist_ok=True)
    memory = {}
    for jj, case in enumerate(cases[chunk::chunks]):
        tag = case["case"]
        path = dest / f"{tag}.npz"
        if path.is_file():
            continue
        key = (case["scene"], case["seed"])
        if key not in memory:
            memory[key] = load_assets(*key)
        tic = time.perf_counter()
        values = compute(case, memory[key], contract)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **values)
        temp.replace(path)
        print(phase, chunk, jj, tag, round(time.perf_counter() - tic, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("register", "train", "public", "target"))
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--chunks", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.chunk < args.chunks
    if args.mode == "register":
        register()
    elif args.mode == "train":
        check()
        for name, seed in [(n, s) for n in SETS for s in SEEDS][args.chunk :: args.chunks]:
            train(name, seed)
    else:
        run(args.mode, args.chunk, args.chunks)
