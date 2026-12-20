"""Secondary control after the measured support test. Compare the same messages."""

from rental import *


def process(idx=0, k=1):
    env = init().env
    yy = []
    cfg = json.loads((data / "endpoint_policies.json").read_text())["metro"]["4.0"]
    for phase, seed, j, start, e in list(series())[idx::k]:
        if phase != "target" or e != 4:
            continue
        v = dict(np.load(here / f"{phase}_{seed}_{j}_{e}.npz"))
        fs = int(np.random.SeedSequence([310862, seed, j, e, 1]).generate_state(3)[2])
        z = env.complete_input("metro", v)
        orig = env.p.fitted_model.__globals__["map_fit"].__globals__["clock_estimate"]
        with env.alteration(z, True):
            new = env.p.fitted_model.__globals__["map_fit"].__globals__["clock_estimate"]
            assert orig != new
            base, _ = env.rt.s.base_fit("metro", z, float(e), fs)
        r, _ = env.solve("metro", z, float(e), cfg, base, uniform=True)
        w = {l: np.expand_dims(m, axis=0) for l, m in v.items()}
        yy.append(rows("bike", w, "uniform", r["our"][None]))
    if yy:
        pd.concat(yy).to_csv(result / f"flatbike_{k}_{idx}.csv", index=False)


def stats(k):
    data1 = pd.concat([pd.read_csv(f) for f in sorted(result.glob(f"flatbike_{k}_*.csv"))])
    P = pd.read_csv(result / "rental.csv")
    assert len(data1) == 48 and data1[["block", "seed"]].drop_duplicates().shape[0] == 48
    df = pd.concat([P[P.eps == 4], data1])
    print(df.groupby("method")[["rmse", "mae"]].mean())
    print(bootstrap(df, ["uniform"])[0])
    data1.to_csv(result / "rental_control.csv", index=False)
    print(bootstrap(P[P.eps == 1], ["Both"])[0])


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        process(*map(int, sys.argv[2:]))
    else:
        import subprocess

        k = 4
        procs = [
            subprocess.Popen([sys.executable, __file__, "fit", str(j), str(k)]) for j in [1, 3]
        ]
        assert all(z.wait() == 0 for z in procs)
        stats(k)
