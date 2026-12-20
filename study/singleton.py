"""Rebuild the original channel from public models, measured series and independent local randomizations."""

from experiment import *
from time import perf_counter

sys.path.insert(0, str(p / "single/work/comprehensive_completion_20261016"))
import completion_env as e

e.torch.set_num_threads(1)


def source(s):
    dd = e.p.scene_data(s)
    bank = {i: e.c.public_assets(s, i, dd) for i in (101, 211, 307)}
    return dd, bank


def replay(s, ids, check=False):
    dd, bank = source(s)
    x = get(s, "primary")
    out = []
    cfg = json.loads((data / "endpoint_policies.json").read_text())[s]
    for i in ids:
        start = int(x["start"][i])
        seed = int(x["seed"][i])
        k = int(x["cond"][i])
        world = e.p.WORLDS[k]
        eps = float(x["eps"][i])
        model, R, pv, errors = bank[{401: 101, 503: 211}.get(seed, seed)]
        a = perf_counter()
        truth, mu = e.rt.s.dp.episode(dd, model, start)
        b = perf_counter()
        records = e.p.draw_records(truth, mu, dd, world, int(x["record_seed"][i]))
        c = perf_counter()
        pk, _ = e.p.GENERALIZED_ENCODE(
            records, mu, dd, R, world, int(x["codec_seed"][i]), "comp", "residual"
        )
        pk.update(mu=mu, errors=errors, pvar=pv, lo=dd["lo"], hi=dd["hi"])
        z = e.complete_input(s, pk)
        t = perf_counter()
        np.testing.assert_allclose(truth, x["truth"][i], atol=1e-7)
        for key in ("counts", "mu", "ng", "pvar", "rad", "errors"):
            np.testing.assert_allclose(z[key], x[key][i], atol=1e-7)
        assert not set(z) & {"truth", "A", "u", "bad", "y"}
        t1 = perf_counter()
        with e.rt.s.physical_bounds(s, z["lo"], z["hi"]):
            base, _ = e.p.fitted_model(
                s,
                z["counts"],
                mu,
                z["rad"],
                z["centers"],
                z["ng"],
                pv,
                eps,
                list(z["views"]),
                errors,
                e.p.MODEL,
                world["alpha"],
                seed,
                symbols=10,
                steps=160,
            )
        policy = cfg[str(eps)]["primary"]
        aux, _ = e.sv.fit(s, z, eps, policy["partner"], policy["config"])
        base = e.rt.bounded(base, z)
        preds = dict(Base=base, Auxiliary=aux, our=e.rt.mix(base, aux, policy["weight"], z))
        end = perf_counter()
        diffs = {key: np.max(abs(val - x[key][i])) for key, val in preds.items()}
        if check:
            for key, val in preds.items():
                np.testing.assert_allclose(val, x[key][i], atol=1e-7)
        out.append(
            dict(
                scene=s,
                i=i,
                seed=seed,
                start=start,
                cond=k,
                forecast=b - a,
                encoder=t - c,
                solve=end - t1,
                **diffs,
            )
        )
    return out


if __name__ == "__main__":
    from argparse import ArgumentParser

    ap = ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    opts = ap.parse_args()
    logs = []
    for s in primary:
        x = get(s, "primary")
        sel = (
            np.arange(len(x["seed"]))
            if opts.all
            else np.array([np.where(x["cond"] == j)[0][0] for j in range(6)])
        )
        rows1 = replay(s, sel[opts.part :: opts.parts])
        logs.extend(rows1)
        if rows1:
            print(s, len(rows1), pd.DataFrame(rows1).max().to_dict(), flush=True)
        pd.DataFrame(logs).to_csv(result / f"singleton_{opts.parts}_{opts.part}.csv", index=False)
