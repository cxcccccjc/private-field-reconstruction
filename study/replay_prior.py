"""Recompute historical comparison predictions using saved public selections and original adapters."""

from experiment import *
import time, os, subprocess
from argparse import ArgumentParser

base = p / "single/outputs/manuscript_20261012/primary_artifact/project/work/next_round"


def run(s, ids, which):
    sys.path.insert(0, str(base))
    import baseline_validation as bv, protocol as pr, experiment_io as ei
    import additional_ue.ternary_old as ut
    import torch

    torch.set_num_threads(1)
    d = bv.scene_data(s)
    x = get(s, "primary")
    choices = json.loads((base / "additional_ue/chosen.json").read_text())["policy"][s]
    orig = pd.read_csv(data / "published_runs.csv.gz").set_index(
        ["scene", "seed", "block", "cond", "method"]
    )
    oscar = bv.load_selection(s, "oscar")["oscar"]
    policy = bv.load_selection(s, "pckv")
    C = [bv.load_selection(s, "neural", v)["neural"] for v in ["uniform", "views"]]
    out = []
    for i in ids:
        seed, b, h, t, cs, rs = [
            int(x[k][i]) for k in ["seed", "block", "cond", "start", "codec_seed", "record_seed"]
        ]
        cfg = bv.WORLDS[h]
        eps = cfg["eps"]
        N = cfg["N"]
        ek = str(float(eps))
        truth, M, R, err = x["truth"][i], x["mu"][i], x["rad"][i, ..., 0], x["errors"][i]
        assert np.array_equal(truth, d["y"][t : t + 8].transpose(1, 0, 2))
        r = pr.draw_records(truth, M, d, cfg, rs)
        pred = {}
        if which != "neural":
            gamma = bv.resolve_pckv_gamma(policy, eps, N)
            fit, _ = bv.pckv_variants(r, M, d, R, cfg, err, seed=cs, gamma=gamma)
            pred.update(dict(zip(["GRR", "GRR-P", "GRR-C", "GRR-X"], fit.values())))
            sel = choices[f"{eps:g}_{N}"]
            contexts, prior = ut.contexts(M, R, err, d)
            for k, mode in [("UE", "raw"), ("UE-X", sel["encoder"])]:
                center, radius = contexts[mode]
                counts = ut.encode_ue(r, center, radius, eps, cs)
                xhat = ut.field(counts, N, eps, center, radius, d)
                pred[k] = xhat if k == "UE" else ut.fused(xhat, prior, sel["gamma"], d)
            pred["OSCAR"] = bv.predict_oscar_native(
                r, d, cfg, oscar[ek]["4"]["configuration"], seed=seed
            )[0]
            for K in [4, 8]:
                q = oscar[ek][str(K)]
                pred[f"OS-C{K}"] = bv.predict_oscar_context(
                    r, M, d, R, cfg, err, q, q["configuration"], K=K, seed=seed
                )[0]
        if which != "classical":
            torch.set_num_threads(2)
            for j in [0, 1]:
                cu, ru, ceu, nu, vu, _ = pr.encode(r, M, d, R, cfg, cs, bool(j))
                for name, key in [("TIME-DMF", "DMF"), ("TTDI", "TTDI")]:
                    z, _ = bv.predict_author(
                        name,
                        cu,
                        M,
                        ru,
                        ceu,
                        eps,
                        vu,
                        err,
                        C[j][ek][name],
                        seed=seed,
                        times=ei.query_times(d, t),
                    )
                    pred[key + ("-V" if j else "")] = z
            torch.set_num_threads(1)
        for name, v in pred.items():
            dif = np.clip(v, d["lo"][:, None, None], d["hi"][:, None, None]) - truth
            val = np.sqrt((dif * dif).mean())
            mae = np.abs(dif).mean()
            src = orig.loc[(s, seed, b, h, name)]
            out.append(
                dict(
                    scene=s,
                    i=i,
                    seed=seed,
                    block=b,
                    cond=h,
                    method=name,
                    rmse=val,
                    mae=mae,
                    err_rmse=abs(val - src.rmse),
                    err_mae=abs(mae - src.mae),
                )
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--method", choices=["classical", "neural", "all"], default="all")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--one", action="store_true")
    args = ap.parse_args()
    root = result / (
        "prior_" + args.method + ("_all" if args.full else "_example" if args.one else "_verified")
    )
    root.mkdir(exist_ok=True)
    if args.part >= 0:
        plan = [
            (s, i)
            for s in (["metro"] if args.one else primary)
            for i in (range(600) if args.full else range(1) if args.one else range(6))
        ]
        jobs = plan[args.part :: args.workers]
        hist = []
        for s in primary:
            ii = [i for u, i in jobs if u == s]
            if ii:
                hist.append(run(s, ii, args.method))
                pd.concat(hist).to_csv(root / f"run_{args.part}.csv", index=False)
        sys.exit(0)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t = time.perf_counter()
    processes = [
        subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--part", str(j)])
        for j in range(args.workers)
    ]
    assert all([z.wait() == 0 for z in processes])
    z = pd.concat([pd.read_csv(root / f"run_{j}.csv") for j in range(args.workers)])
    assert (
        len(z)
        == (1800 if args.full else 1 if args.one else 18)
        * dict(classical=9, neural=4, all=13)[args.method]
    )
    print(
        time.perf_counter() - t,
        z.groupby("method")[["rmse", "mae", "err_rmse", "err_mae"]].max().to_string(),
    )
    assert z[["err_rmse", "err_mae"]].to_numpy().max() < 1e-6
