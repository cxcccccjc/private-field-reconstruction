"""Event values and trip starts in the 2016–17 Capital Bikeshare archives. Fixed plan in trips_plan.md."""

from rental import *
import ue_pair as ue
from pathlib import Path
from trip_data import h
import hashlib, subprocess


def engine():
    a = attach("trip_engine", "experiment.py")
    a.DATA = h
    a.MODELS = h / "models"
    return a


def prepare():
    assert (
        hashlib.sha256((p / "trips_plan.md").read_bytes()).hexdigest().upper()
        == (p / "trips_lock.txt").read_text().strip()
    )
    if not (h / "hist.npz").exists():
        from trip_data import get as fetch

        fetch()
    z = np.load(h / "hist.npz")
    y = z["mean"].reshape(-1, 1, 8) / 60.0
    ok = np.isfinite(y).all((1, 2))
    idx = pd.date_range("2016-01-01", periods=y.size, freq="h")
    stamps = idx.astype("datetime64[s]").astype("int64").to_numpy()[::8][ok]
    gen = attach("prepared_trip", "prepare.py")
    cal = gen.calendar(idx).reshape(-1, 8, 4).mean(1)[ok]
    y = y[ok]
    cnt = z["cnt"].reshape(-1, 8)[ok]
    slots = max(16384, 2 ** int(np.ceil(np.log2(cnt.sum(1).max()))))
    te, mid, ve = [int(len(y) * v) for v in [0.6, 0.7, 0.8]]
    ids = {
        k: gen.select(stamps, a, b, m)
        for k, a, b, m in [
            ("error", te, mid, 25),
            ("public", mid, ve, 12),
            ("target", ve, len(y), 32),
        ]
    }
    mean = y[:te].mean((0, 2))
    std = y[:te].std((0, 2))
    dt = np.log1p(np.r_[1.0, np.diff(stamps) / np.median(np.diff(stamps))])
    np.savez_compressed(
        h / "trips.npz",
        y=(y - mean) / std,
        mean=mean,
        std=std,
        te=te,
        mid=mid,
        ve=ve,
        cal=cal,
        ts=stamps,
        dt=dt,
        cadence=3600.0,
        duration=np.full(len(y), 7.0),
        lo=(0 - mean) / std,
        hi=(60 - mean) / std,
    )
    A = np.concatenate([cnt[j : j + 8] for j in ids["target"]])
    info = dict(
        starts=ids,
        n_windows=len(y),
        slots=slots,
        min_count=int(A.sum(1).min()),
        max_count=int(A.sum(1).max()),
        target_total=int(A.sum()),
        avg_activity=A.sum(1).mean() / slots,
    )
    print(info, flush=True)
    (h / "trips.json").write_text(json.dumps(info, indent=2))
    ext = engine()
    for seed in [401, 409]:
        ext.train("trips", seed)


class Replay:
    def __init__(self):
        self.meta = json.loads((h / "trips.json").read_text())
        self.slots = self.meta["slots"]
        D = np.load(h / "trips.npz")
        self.mean = float(D["mean"][0])
        self.std = float(D["std"][0])
        z = np.load(h / "hist.npz")
        self.idx = np.where(np.isfinite(z["mean"].reshape(-1, 8)).all(1))[0]
        self.s = np.r_[0, np.cumsum(z["cnt"])]
        self.seconds = z["length"]

    def event(self, t, F, avg=False):
        n = self.slots
        A = np.zeros((1, 8, n), bool)
        u = np.zeros(A.shape)
        y = u.copy()
        for j in range(8):
            k = 8 * self.idx[t + j]
            ids = self.s[k : k + 9]
            nodes = np.repeat(np.arange(8), np.diff(ids))
            m = len(nodes)
            A[0, j, :m] = 1
            u[0, j, :m] = grid[nodes]
            y[0, j, :m] = (
                F[0, j, nodes]
                if avg
                else (self.seconds[ids[0] : ids[-1]] / 60.0 - self.mean) / self.std
            )
            np.testing.assert_allclose(
                np.bincount(nodes, weights=y[0, j, :m]) / np.diff(ids), F[0, j], atol=1e-11
            )
        return dict(
            A=A, u=u, y=y, bad=np.zeros((1, n), bool), rho_i=np.zeros((1, n)), a=np.zeros((1, n, 4))
        )

    def plans(self):
        for phase in ["public", "target"]:
            for j, t in enumerate(self.meta["starts"][phase]):
                for seed in [401, 409]:
                    for eps in [1, 4]:
                        for ideal in [0, 1]:
                            if ideal and phase == "public" and eps == 4:
                                continue
                            yield phase, j, t, seed, eps, ideal

    def path(self, phase, j, t, seed, eps, ideal):
        return h / f"counts_{phase}_{j}_{seed}_{eps}_{ideal}.npz"

    def fit(self, i, n):
        ext = engine()
        env = ext.env
        assets = {seed: ext.load_assets("trips", seed) for seed in [401, 409]}
        cfg = json.loads((data / "endpoint_policies.json").read_text())["metro"]["4.0"]
        for phase, j, t, seed, eps, ideal in list(self.plans())[i::n]:
            dest = self.path(phase, j, t, seed, eps, ideal)
            if dest.exists():
                continue
            d, net, cal = assets[seed]
            F, M = ext.dp.episode(d, net, t)
            rec = self.event(t, F, ideal)
            world = dict(N=self.slots, eps=eps, rho=0.6, alpha=0.0, attack="positive")
            rs, cs, fs = map(
                int,
                np.random.SeedSequence(
                    [771891, seed, j, eps, int(phase == "target")]
                ).generate_state(3),
            )
            pkt, _ = env.p.GENERALIZED_ENCODE(rec, M, d, cal["R"], world, cs, "comp", "residual")
            pkt.update(mu=M, errors=cal["errors"], pvar=cal["pvar"], lo=d["lo"], hi=d["hi"])
            z = env.complete_input("metro", pkt)
            out = {}
            if eps == 4 and phase == "target":
                base, _ = env.rt.s.base_fit("metro", z, float(eps), fs)
                pred, _ = env.solve("metro", z, float(eps), cfg, base)
                out["our"] = pred["our"]
            np.savez_compressed(
                dest,
                **z,
                **out,
                truth=F,
                start=t,
                seed=seed,
                block=j,
                eps=eps,
                cond=3 if eps == 1 else 0,
                record_seed=rs,
                codec_seed=cs,
            )

    def get(self, phase, eps, ideal):
        items = [
            dict(np.load(self.path(*args)))
            for args in self.plans()
            if args[0] == phase and args[-2:] == (eps, ideal)
        ]
        return {k: np.stack([y[k] for y in items]) for k in items[0]}

    def eval(self):
        frames = []
        logs = {}
        paired = {}
        for e in (1, 4):
            a = self.get("public", e, 0)
            x = self.get("target", e, 0)
            calls = {int(i): int(j) for u in [a, x] for i, j in zip(u["record_seed"], u["start"])}
            assert len(calls) == len(a["eps"]) + len(x["eps"])

            def rec(F, rs, *args):
                return self.event(calls[int(rs)], F)

            sg.draw_records = ue.draw_records = rec
            for k, Y in [("forecast", x["mu"])]:
                frames.append(rows("trips", x, k, Y))
            for name in ["field", "unrestricted", "UE-M", "UE-W", "mean-event", "local"]:
                if name == "local" and e == 1:
                    continue
                if name in ["field", "mean-event"] and e == 4:
                    Y = self.get("target", e, int(name == "mean-event"))["our"]
                else:
                    u, v = a, x
                    with intervention(name if name == "unrestricted" and e == 1 else "full"):
                        if name == "mean-event":
                            u, v = [self.get(k, e, 1) for k in ["public", "target"]]
                            sg.draw_records = lambda F, rs, *args: self.event(
                                calls[int(rs)], F, True
                            )
                        if name.startswith("UE"):
                            idx = int(name == "UE-W")
                            if idx == 0:
                                W = {
                                    k: np.stack(
                                        [ue.obtain(q, i, "trips") for i in range(len(q["eps"]))],
                                        axis=1,
                                    )
                                    for k, q in [("public", u), ("primary", v)]
                                }
                            ct.measure = lambda s, y, d, phase: W[phase][idx]
                            ct.forward = lambda cs, R, mu, E, d, e: ue.inverse(
                                cs, R, mu, E, d, e, idx
                            )
                        else:
                            ct.measure = (
                                lambda s, y, d, phase: np.stack(
                                    [sg.acquire_d(y, i, d) for i in range(len(y["eps"]))]
                                )
                                if d == 3
                                else y["counts"]
                            )
                        Y, _, _, z = ct.calibrate("trips", u, v, 3 if e == 1 else 1, e)
                        logs[str(e) + name] = z
                frames.append(rows("trips", x, name, Y))
        df = pd.concat(frames)
        print(df.groupby(["eps", "method"])[["rmse", "mae"]].mean().round(6), flush=True)
        for e in [1, 4]:
            est, _ = bootstrap(df[df.eps == e], ["UE-M", "unrestricted"])
            print(e, est, flush=True)
            paired[str(e)] = est
        df.to_csv(result / "trips.csv", index=False)
        (result / "trips.json").write_text(
            json.dumps(dict(paired=paired, calibration=logs), indent=2)
        )


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prepare()
    if sys.argv[1] == "fit":
        Replay().fit(*map(int, sys.argv[2:]))
    if sys.argv[1] == "eval":
        Replay().eval()
    if sys.argv[1] == "jobs":
        n = int(sys.argv[2])
        jobs = [
            subprocess.Popen([sys.executable, __file__, "fit", str(i), str(n)]) for i in range(n)
        ]
        assert all([j.wait() == 0 for j in jobs])
        Replay().eval()
