"""Reconstruct new sources locally. The artifact omits individual rides and raw archives."""

from pathlib import Path
import hashlib, sys, json, zipfile, io, time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen, Request
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
store = root / "delay"
raw = store / "temporary"
sites = ["kitchen", "oil", "chicago"]
urls = [
    ("https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip", None),
    (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTm2.csv",
        9677236,
    ),
]
qbytes = [10031818, 27175217, 38779477, 16721104, 9565886, 28718468, 42361393, 18404594]


def verify():
    assert (
        hashlib.sha256((root / "delay_plan.md").read_bytes()).hexdigest().upper()
        == (root / "delay_lock.txt").read_text().strip()
    )


def download(url, size, entries):
    def read(a):
        for j in range(5):
            try:
                if size is None:
                    with urlopen(url, timeout=90) as response:
                        return response.read()
                b = min(size - 1, a + 2097151)
                with urlopen(
                    Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=80
                ) as response:
                    assert (
                        response.status == 206
                        and response.headers.get("Content-Range") == f"bytes {a}-{b}/{size}"
                    )
                    x = response.read()
                assert len(x) == b - a + 1
                return x
            except Exception:
                if j == 4:
                    raise
                time.sleep(j + 1)

    with ThreadPoolExecutor(max_workers=6) as pool:
        buffer = b"".join(pool.map(read, range(0, size or 1, 2097152)))
    info = dict(url=url, size=len(buffer), sha256=hashlib.sha256(buffer).hexdigest())
    entries.append(info)
    checkpoint = store / "sources.json"
    if checkpoint.exists():
        assert info in json.loads(checkpoint.read_text())
    print(info, flush=True)
    return io.BytesIO(buffer)


def chicago(files):
    chunks = []
    for i, size in enumerate(qbytes):
        name = f"Divvy_Trips_{2018 + i // 4}_Q{1 + i % 4}"
        url = f"https://divvy-tripdata.s3.amazonaws.com/{name}.zip"
        with zipfile.ZipFile(download(url, size, files)) as z:
            frame = pd.read_csv(z.open(name + ".csv"), encoding="latin1", usecols=[1, 4], dtype=str)
            frame.columns = ["time", "seconds"]
            t = pd.to_datetime(frame.time, format="mixed", errors="coerce").dt.floor("h")
            v = pd.to_numeric(frame.seconds.str.replace(",", "", regex=False), errors="coerce")
            x = pd.DataFrame(dict(time=t, duration=v)).dropna()
            x = x[x.duration >= 0].copy()
            x.duration = x.duration.clip(upper=3600) / 60
            print(name, len(frame), len(x), x.time.min(), x.time.max(), flush=True)
            chunks.append(x)
    df = pd.concat(chunks, ignore_index=True).sort_values(["time", "duration"], ignore_index=True)
    ids = pd.date_range("2018-01-01", "2019-12-31 23:00", freq="h")
    df = df[(df.time >= ids[0]) & (df.time <= ids[-1])]
    summary = df.groupby("time").duration.agg(["mean", "size"]).reindex(ids)
    n = summary["size"].fillna(0).to_numpy("int64")
    assert n.sum() == len(df)
    return ids, summary["mean"].to_numpy(), n, df.duration.to_numpy("float64")


def load(name, files):
    if name == "chicago":
        return chicago(files)
    obj = download(*urls[sites.index(name)], files)
    if name == "kitchen":
        key = "T1"
        with zipfile.ZipFile(obj) as z:
            f = pd.read_csv(z.open("energydata_complete.csv"), usecols=["date", key])
    else:
        key = "OT"
        f = pd.read_csv(obj, usecols=["date", key])
    idx = pd.DatetimeIndex(pd.to_datetime(f.date))
    assert np.unique(np.diff(idx.astype("datetime64[s]").astype("int64"))).tolist() == [
        600 if name == "kitchen" else 900
    ]
    return idx, f[key].to_numpy("float64"), None, None


def prepare(name, files):
    from rental import attach

    gen = attach("delay_calendar", "prepare.py")
    idx, obs, counts, durations = load(name, files)
    cad = dict(kitchen=600, oil=900, chicago=3600)[name]
    lo, hi = dict(kitchen=(-30, 60), oil=(-80, 200), chicago=(0, 60))[name]
    m = len(idx) // 8 * 8
    obs = obs[:m].reshape(-1, 8)
    ok = np.isfinite(obs).all(1)
    y = obs[ok][:, None, :]
    ts = idx[:m].astype("datetime64[s]").astype("int64").to_numpy()[::8][ok]
    cal = gen.calendar(idx[:m]).reshape(-1, 8, 4).mean(1)[ok]
    dt = np.log1p(np.r_[1.0, np.diff(ts) / np.median(np.diff(ts))])
    te, mid, ve = [int(len(y) * v) for v in (0.5, 0.6, 0.8)]
    starts = {
        k: list(range(a + 16, b - 7, 24))
        for k, a, b in [("error", te, mid), ("public", mid, ve), ("target", ve, len(y))]
    }
    assert all(len(ids) > 2 for ids in starts.values())
    mean = y[:te].mean((0, 2))
    std = y[:te].std((0, 2))
    N = 2048
    meta = dict(starts=starts, windows=len(y), raw_windows=len(ok), cadence=cad)
    if name == "chicago":
        bins = counts.reshape(-1, 8)[ok]
        N = max(16384, 2 ** int(np.ceil(np.log2(bins.sum(1).max()))))
        starts0 = np.r_[0, np.cumsum(counts)][:-1].reshape(-1, 8)[ok]
        np.savez_compressed(raw / "events.npz", index=starts0, count=bins, duration=durations)
        meta.update(
            total=len(durations),
            sum_by_split={k: sum(int(bins[j : j + 8].sum()) for j in v) for k, v in starts.items()},
        )
    np.savez_compressed(
        raw / (name + ".npz"),
        y=(y - mean) / std,
        mean=mean,
        std=std,
        te=te,
        mid=mid,
        ve=ve,
        cal=cal,
        ts=ts,
        dt=dt,
        cadence=cad,
        duration=np.full(len(y), 7.0),
        lo=(lo - mean) / std,
        hi=(hi - mean) / std,
        N=N,
    )
    meta.update(slots=N, split=[te, mid, ve])
    save = store / (name + ".json")
    if save.exists():
        assert json.loads(save.read_text()) == meta
    save.write_text(json.dumps(meta, indent=2))
    print(
        name,
        len(y),
        N,
        {k: len(v) for k, v in starts.items()},
        meta.get("sum_by_split"),
        flush=True,
    )


def train(name):
    from rental import attach

    net = attach("delayed_fit", "experiment.py")
    net.DATA = raw
    net.MODELS = raw / "models"
    meta = json.loads((store / f"{name}.json").read_text())
    (raw / f"{name}.json").write_text(json.dumps(meta))
    net.train(name, 421)
    d, model, _ = net.load_assets(name, 421)
    pack = {}
    for phase, starts in meta["starts"].items():
        blocks = []
        for t in starts:
            # Read only the first 8 windows. Roll out 16 steps and discard the gap.
            field, mu = net.dp.episode(d, model, t - 8, 16)
            np.testing.assert_array_equal(field[:, 8:], d["y"][t : t + 8].transpose(1, 0, 2))
            blocks.append(mu[0, 8:])
        pack[phase] = np.stack(blocks)
    errors = np.stack([d["y"][t : t + 8, 0] for t in meta["starts"]["error"]]) - pack["error"]
    pack["R"] = np.maximum(0.15, np.quantile(abs(errors), 0.9, axis=(0, 2)))
    np.savez_compressed(raw / f"{name}_forecast.npz", **pack)
    print(name, "prepared delayed forecasts", flush=True)


if __name__ == "__main__":
    verify()
    raw.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:]:
        for name in sys.argv[1:]:
            train(name)
    else:
        files = []
        for name in sites:
            prepare(name, files)
        (store / "sources.json").write_text(json.dumps(files, indent=2))
        for name in sites:
            train(name)
