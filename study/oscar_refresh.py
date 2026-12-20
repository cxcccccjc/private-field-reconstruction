"""Regenerate the three fixed OSCAR configurations with separate client randomness per site and case."""

from replay_prior import base, get, primary, sys, json, np, pd, p, result, os, subprocess, time
import math
from pathlib import Path
from argparse import ArgumentParser


# The function below is the project's numerical OSCAR port from paper_baselines.py.
# Only the generator inputs to the bit and value releases are changed.
def private_fit(source, i, m, c):
    def oscar(
        values,
        presence,
        epsilon=4.0,
        seed=11,
        rank=8,
        epochs=160,
        attack=None,
        interpretation="piecewise",
        value_sensitivity=2.0,
    ):
        from paper_baselines import lapcrh, nn, torch

        client = np.random.SeedSequence([627971, source, i, m, c])
        mask_rng, value_rng = [np.random.default_rng(t) for t in client.spawn(2)]
        M, T, K = values.shape
        prob_keep = 1 / (1 + math.exp(-epsilon / 4))
        q = 1 - prob_keep
        rr = np.where(mask_rng.random(presence.shape) < prob_keep, presence, 1 - presence)
        bad = np.zeros(M, dtype=bool) if attack is None else attack
        rr[bad] = 1
        noisy = values.reshape(M, T * K) + value_rng.laplace(
            0, 2 * value_sensitivity / epsilon, size=(M, T * K)
        )
        if bad.any():
            noisy[bad] += 1.2
        zz = rr.reshape(M, T * K).astype(float)
        eta = np.clip((zz.sum(axis=0) - M * q) / (prob_keep - q), 0, M)
        p1 = eta / M * prob_keep + (1 - eta / M) * q
        torch.manual_seed(seed)
        u = nn.Parameter(torch.randn(M, rank, dtype=torch.float64) * 0.05)
        v = nn.Parameter(torch.randn(rank, T * K, dtype=torch.float64) * 0.05)
        if "--cuda" in sys.argv:
            from oscar_device import fit

            U, V = fit(
                u.detach().numpy(),
                v.detach().numpy(),
                np.ascontiguousarray(zz),
                np.ascontiguousarray(p1),
                epochs,
            )
            u, v = torch.tensor(U), torch.tensor(V)
        else:
            zt = torch.tensor(zz)
            bias = torch.tensor(p1)[None, :]
            opt = torch.optim.Adam([u, v], lr=0.035)
            for _ in range(epochs):
                prob = 0.5 * torch.sigmoid(u @ v) + 0.5 * bias
                loss = -(zt * torch.log(prob) + (1 - zt) * torch.log1p(-prob)).sum() + 0.001 * (
                    torch.linalg.vector_norm(u) + torch.linalg.vector_norm(v)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        score = torch.sigmoid(u @ v).detach().numpy()
        order = np.argsort(-score.ravel())
        linear = 1 - 2 * score.ravel()[order] + 0.001
        cs = np.r_[0, np.cumsum(linear)]
        k = np.arange(cs.size)
        obj = cs + (k - eta.sum()) ** 2
        take = int(np.argmin(obj))
        mask = np.zeros(score.size, dtype=bool)
        mask[order[:take]] = True
        mask = mask.reshape(M, T * K)
        truth, weights = lapcrh(noisy, mask, interpretation=interpretation)
        return truth.reshape(T, K), dict(
            mask_density=float(mask.mean()), iterations=epochs, selected_cardinality=take
        )

    return oscar


def run(tasks, out):
    sys.path.insert(0, str(base))
    import baseline_validation as bv, protocol as pr, torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    d = {s: bv.scene_data(s) for s in primary}
    x = {s: get(s, "primary") for s in primary}
    oscar = {s: bv.load_selection(s, "oscar")["oscar"] for s in primary}
    t0 = time.perf_counter()
    log = []
    for source, i in tasks:
        s = primary[source]
        a = x[s]
        seed, b, h, t, cs, rs = [
            int(a[k][i]) for k in ["seed", "block", "cond", "start", "codec_seed", "record_seed"]
        ]
        cfg = bv.WORLDS[h]
        ek = str(float(cfg["eps"]))
        truth, M, R, err = a["truth"][i], a["mu"][i], a["rad"][i, ..., 0], a["errors"][i]
        np.testing.assert_array_equal(truth, d[s]["y"][t : t + 8].transpose(1, 0, 2))
        r = pr.draw_records(truth, M, d[s], cfg, rs)
        q = oscar[s][ek]
        for m, name in enumerate(["OSCAR", "OS-C4", "OS-C8"]):
            site = []

            def fn(*args, **kw):
                c = len(site)
                site.append(c)
                return private_fit(int(source), int(i), m, c)(*args, **kw)

            bv.oscar = fn
            bv.oscar_context.__globals__["oscar"] = fn
            if m == 0:
                v = bv.predict_oscar_native(r, d[s], cfg, q["4"]["configuration"], seed=seed)[0]
            else:
                K = m * 4
                choice = q[str(K)]
                v = bv.predict_oscar_context(
                    r, M, d[s], R, cfg, err, choice, choice["configuration"], K=K, seed=seed
                )[0]
            assert len(site) == len(truth)
            err1 = np.clip(v, d[s]["lo"][:, None, None], d[s]["hi"][:, None, None]) - truth
            log.append(
                dict(
                    scene=s,
                    seed=seed,
                    block=b,
                    cond=h,
                    start=t,
                    eps=cfg["eps"],
                    method=name,
                    rmse=np.sqrt((err1 * err1).mean()),
                    mae=np.abs(err1).mean(),
                    i=i,
                )
            )
        if len(log) % 15 == 0 or len(log) == len(tasks) * 3 or len(log) == 3:
            pd.DataFrame(log).to_csv(out, index=False)
            print(out.name, len(log), round(time.perf_counter() - t0, 1), flush=True)


def merge(outdir, count):
    x = pd.concat([pd.read_csv(outdir / f"run{j}.csv") for j in range(count)])
    assert len(x) == 5400 and np.isfinite(x[["rmse", "mae"]].values).all()
    assert not x.duplicated(["scene", "method", "seed", "block", "cond"]).any()
    print(x.groupby(["scene", "method"])[["rmse", "mae"]].mean().to_string(), flush=True)
    return x.sort_values(["scene", "i", "method"]).drop(columns="i")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--cuda", action="store_true")
    opt = ap.parse_args()
    outdir = result / ("refresh_cuda" if opt.cuda else "refresh_workers")
    outdir.mkdir(exist_ok=True)
    # Balance the three scene costs and six acquisition settings across workers.
    ids = np.random.default_rng(81094).permutation([(s, i) for s in range(3) for i in range(600)])
    if opt.cuda:
        ids = ids[::-1]
    if opt.part >= 0:
        run(ids[opt.part :: opt.jobs], outdir / f"run{opt.part}.csv")
    else:
        ps = [
            subprocess.Popen(
                [sys.executable, __file__, "--jobs", str(opt.jobs), "--part", str(j)]
                + (["--cuda"] if opt.cuda else [])
            )
            for j in range(opt.jobs)
        ]
        assert all([z.wait() == 0 for z in ps])
        x = merge(outdir, opt.jobs)
        x.to_csv(
            result / ("oscar_cuda.csv.gz" if opt.cuda else "refreshed_oscar.csv.gz"), index=False
        )
        old = p / "data/refreshed_oscar.csv.gz"
        if old.exists():
            pd.testing.assert_frame_equal(
                x.reset_index(drop=True), pd.read_csv(old), rtol=1e-7, atol=1e-8
            )
