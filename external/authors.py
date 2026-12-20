"""Replay two pinned author networks on the identical external D10 counts."""

import argparse
from experiment import *
from baseline_validation import predict_author
from experiment_io import query_times

LOCK = HERE / "authors_contract.json"
VENDOR = ENGINE / "outputs/manuscript_20261012/primary_artifact/project/work/upgrade/vendor"
NETWORKS = ["TIME-DMF", "TTDI"]


def register_authors():
    if LOCK.exists():
        return
    assert not list((HERE / "target").glob("*.npz"))
    assert not list((HERE / "authors").glob("*.npz"))
    contract = check()
    source = read(HERE / "neural_source.json")
    assert source["scene"] == "metro" and source["report_view"] == "views" and source["public_only"]
    assert all(
        source["neural"][str(float(ep))][model]["config"]["epochs"] == 1500
        for ep in EPS
        for model in NETWORKS
    )
    files = [
        CONTRACT,
        HERE / "authors.py",
        HERE / "neural_source.json",
        VENDOR / "Time-DMF/model_package/mamba_dmf_module.py",
        VENDOR / "TTDI/compared_experiment/alg/TTDI.py",
    ]
    save(
        LOCK,
        dict(
            registered=env.stamp(),
            target_cases=[v["case"] for v in contract["cases"] if v["phase"] == "target"],
            task="All 256 external test inputs, unchanged D10 counts and public context. Transfer metro hyperparameters selected on the original views interface. Fit from the released counts. One public block for executable timing excluded from target statistics.",
            choices=source["neural"],
            seed="fit_seed from manifest, common between algorithms",
            sha256={p.relative_to(HERE).as_posix(): digest(p) for p in files},
        ),
    )
    print("Frozen author protocol", digest(LOCK))


def run_authors(phase, chunk, chunks):
    main = check()
    policy = read(LOCK)
    for path, sha in policy["sha256"].items():
        from source_checks import check_registered

        check_registered(HERE / path, sha)
    assets = {k: dataset(k) for k in SETS}
    dest = HERE / ("authors" if phase == "target" else "timing")
    dest.mkdir(exist_ok=True)
    jobs = [x for x in main["cases"] if x["phase"] == phase]
    if phase == "public":
        jobs = jobs[:1]
    for jj, case in enumerate(jobs[chunk::chunks]):
        tag = case["case"]
        path = dest / f"{tag}.npz"
        if path.exists():
            continue
        with np.load(HERE / phase / f"{tag}.npz", allow_pickle=False) as z:
            obs = {
                k: z[k] for k in ("counts", "mu", "rad", "centers", "views", "errors", "lo", "hi")
            }
        times = query_times(assets[case["scene"]], case["start"])
        np.testing.assert_allclose(times, np.arange(64).reshape(8, 8), atol=1e-12)
        eps = float(case["epsilon"])
        cfg = policy["choices"][str(eps)]
        out = {}
        for model in NETWORKS:
            tic = time.perf_counter()
            pred, diag = predict_author(
                model,
                obs["counts"],
                obs["mu"],
                obs["rad"],
                obs["centers"],
                eps,
                list(obs["views"]),
                obs["errors"],
                cfg[model],
                seed=case["fit_seed"],
                times=times,
            )
            final = env.rt.bounded(pred, obs)
            assert np.isfinite(final).all() and final.shape == obs["mu"].shape
            assert len(diag["training_loss"]) == 1500
            assert np.isfinite(diag["training_loss"]).all()
            out[model] = final
            out[model + "_parameters"] = diag["parameters"]
            out[model + "_seconds"] = time.perf_counter() - tic
            out[model + "_loss"] = np.asarray(diag["training_loss"])
            print(
                chunk,
                jj,
                tag,
                model,
                diag["parameters"],
                round(out[model + "_seconds"], 3),
                "s",
                flush=True,
            )
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **out)
        temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("register", "public", "target"))
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--chunks", type=int, default=1)
    args = p.parse_args()
    if args.mode == "register":
        register_authors()
    else:
        run_authors(args.mode, args.chunk, args.chunks)
