"""Weather at measured Capital Bikeshare rental hours. Public aggregate replay only."""

from analysis import *
from ablate import intervention
import channels as ch, context as ct, signed as sg
import importlib.util as iu
import zipfile, hashlib

here = p / "bike"
nslots = 8192
source = p.parent / "external"


def attach(name, f):
    sp = iu.spec_from_file_location(name, source / f)
    a = iu.module_from_spec(sp)
    sp.loader.exec_module(a)
    return a


def init():
    ext = attach("transferfit", "experiment.py")
    ext.DATA = here
    ext.MODELS = here / "models"
    return ext


def prep():
    util = attach("aggregate", "prepare.py")
    with zipfile.ZipFile(here / "uci.zip") as z:
        raw = pd.read_csv(z.open("hour.csv"))
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.dteday) + pd.to_timedelta(raw.hr, unit="h"))
    assert raw.index.is_unique
    f = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="h"))
    M = len(f) // 8
    w = f.temp.to_numpy()[: 8 * M].reshape(M, 1, 8)
    ok = np.isfinite(w).all((1, 2))
    y = w[ok]
    starts = f.index.astype("datetime64[s]").astype("int64").to_numpy()[: 8 * M : 8][ok]
    cnt = f.cnt.to_numpy()[: 8 * M].reshape(M, 8)[ok].astype(int)
    assert cnt.sum(1).max() <= nslots
    cal = util.calendar(f.index)[: 8 * M].reshape(M, 8, 4).mean(1)[ok]
    te, mid, ve = [int(len(y) * v) for v in [0.6, 0.7, 0.8]]
    ids = {
        k: util.select(starts, a, b, m)
        for k, a, b, m in [
            ("error", te, mid, 25),
            ("public", mid, ve, 12),
            ("target", ve, len(y), 32),
        ]
    }
    mean = y[:te].mean((0, 2))
    std = y[:te].std((0, 2))
    dt = np.log1p(np.r_[1.0, np.diff(starts) / np.median(np.diff(starts))])
    np.savez_compressed(
        here / "bike.npz",
        y=(y - mean) / std,
        mean=mean,
        std=std,
        te=te,
        mid=mid,
        ve=ve,
        cal=cal,
        ts=starts,
        dt=dt,
        cadence=3600.0,
        duration=np.full(len(y), 7.0),
        lo=(0 - mean) / std,
        hi=(1 - mean) / std,
    )
    np.save(here / "rental.npy", cnt)
    A = np.concatenate([cnt[j : j + 8] for j in ids["target"]])
    info = dict(
        starts=ids,
        n_windows=len(y),
        slots=nslots,
        min_count=int(A.sum(1).min()),
        max_count=int(A.sum(1).max()),
        target_total=int(A.sum()),
        avg_activity=A.sum(1).mean() / nslots,
        sha256=hashlib.sha256((here / "uci.zip").read_bytes()).hexdigest(),
    )
    print(info, flush=True)
    (here / "bike.json").write_text(json.dumps(info, indent=2))
    ext = init()
    for seed in (401, 409):
        ext.train("bike", seed)


def gen_event(F, cnt):
    A = np.zeros((1, 8, nslots), bool)
    u = np.zeros(A.shape)
    y = u.copy()
    for t in range(8):
        g = np.repeat(np.arange(8), cnt[t])
        m = len(g)
        A[0, t, :m] = 1
        u[0, t, :m] = grid[g]
        y[0, t, :m] = F[0, t, g]
    # The last two arrays are unused population diagnostics in the older encoder.
    return dict(
        A=A,
        u=u,
        y=y,
        bad=np.zeros((1, nslots), bool),
        rho_i=np.zeros((1, nslots)),
        a=np.zeros((1, nslots, 4)),
    )


def series():
    sets = json.loads((here / "bike.json").read_text())["starts"]
    for phase in ["public", "target"]:
        for seed in [401, 409]:
            for j, start in enumerate(sets[phase]):
                for e in (1, 4):
                    yield phase, seed, j, start, e


def fit(part=0, pieces=1):
    ext = init()
    env = ext.env
    cnt = np.load(here / "rental.npy")
    configs = json.loads((data / "endpoint_policies.json").read_text())["metro"]
    assets = {}
    for phase, seed, j, start, e in list(series())[part::pieces]:
        dest = here / f"{phase}_{seed}_{j}_{e}.npz"
        if dest.exists():
            continue
        if seed not in assets:
            assets[seed] = ext.load_assets("bike", seed)
        d, net, cal = assets[seed]
        F, mu = ext.dp.episode(d, net, start)
        rs, cs, fs = map(
            int,
            np.random.SeedSequence([310862, seed, j, e, int(phase == "target")]).generate_state(3),
        )
        rec = gen_event(F, cnt[start : start + 8])
        world = dict(N=nslots, eps=e, rho=0.6, alpha=0, attack="positive")
        pkt, _ = env.p.GENERALIZED_ENCODE(rec, mu, d, cal["R"], world, cs, "comp", "residual")
        pkt.update(mu=mu, errors=cal["errors"], pvar=cal["pvar"], lo=d["lo"], hi=d["hi"])
        si = env.complete_input("metro", pkt)
        pred = {}
        if phase == "target":
            base, _ = env.rt.s.base_fit("metro", si, float(e), fs)
            pred, _ = env.solve("metro", si, float(e), configs[str(float(e))], base)
        np.savez_compressed(
            dest,
            **si,
            **pred,
            truth=F,
            record_seed=rs,
            codec_seed=cs,
            seed=seed,
            block=j,
            eps=e,
            cond=3 if e == 1 else 0,
            start=start,
        )


def evaluate():
    cnt = np.load(here / "rental.npy")
    memory = {}

    def loadphase(key):
        packs = []
        for phase, seed, j, start, e in series():
            if phase != key:
                continue
            v = dict(np.load(here / f"{phase}_{seed}_{j}_{e}.npz"))
            rs = int(v["record_seed"])
            assert rs not in memory
            memory[rs] = cnt[start : start + 8]
            packs.append(v)
        return {k: np.stack([l[k] for l in packs]) for k in packs[0]}

    a, x = map(loadphase, ["public", "target"])

    def new_records(F, rs, *args):
        return gen_event(F, memory[rs])

    ch.draw_records = sg.draw_records = new_records
    bank = {
        k: np.stack([ch.acquire(w, i) for i in range(len(w["eps"]))], axis=1)
        for k, w in [("public", a), ("target", x)]
    }
    methods = {k: aligned("bike", x, a, bank, j)[0] for j, k in enumerate(["OUE", "HR", "Subset"])}
    methods.update(single=x["our"], forecast=x["mu"])
    q = x["eps"] == 1
    rows_list = [rows("bike", x, k, f) for k, f in methods.items()]
    log = {}
    for name, k in [("full", "field"), ("unrestricted", "Both")]:
        with intervention(name):
            ct.measure = lambda s, y, d, phase: np.stack(
                [
                    sg.acquire_d(y, i, d) if y["eps"][i] == 1 else y["counts"][i]
                    for i in range(len(y["eps"]))
                ]
            )
            pred, _, _, details = ct.calibrate("bike", a, x, 3, 1)
            log[k] = details
            if k == "field":
                v = x["our"].copy()
                v[q] = pred
                rows_list.append(rows("bike", x, k, v))
            else:
                rows_list.append(rows("bike", {k: v[q] for k, v in x.items()}, k, pred))
    df = pd.concat(rows_list)
    df.to_csv(result / "rental.csv", index=False)
    print(df.groupby(["eps", "method"])[["rmse", "mae"]].mean().round(6))
    for e in (1, 4):
        band, _ = bootstrap(df[df.eps == e], ["HR", "OUE", "Subset"])
        print(e, band)
        log[str(e)] = band
    (result / "rental.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    if sys.argv[1] == "fit":
        fit(*map(int, sys.argv[2:]))
    if sys.argv[1] == "eval":
        evaluate()
    if sys.argv[1] == "jobs":
        import subprocess

        jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        workers = [
            subprocess.Popen([sys.executable, __file__, "fit", str(j), str(jobs)])
            for j in range(jobs)
        ]
        assert all(v.wait() == 0 for v in workers)
        evaluate()
