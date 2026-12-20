"""Prepare a native 15-minute ETTm1 series from an unmodified source CSV."""

from pathlib import Path
import hashlib
import json
import urllib.request
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SRC = HERE / "raw/ETTm1.csv"
SHA = "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"
LICENSE_SHA = "83cbb5c31415b1d0ee1d20d35dae3fda3a045b85fae9364cc57facc9cd6e0946"
PIN = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
URL = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{PIN}/ETT-small/ETTm1.csv"


def select(a, b, k):
    # Each block contains eight windows of history and eight evaluation windows.
    candidates = np.arange(a + 8, b - 7, 16)
    assert len(candidates) >= k
    return candidates[np.linspace(0, len(candidates) - 1, k, dtype=int)].tolist()


def prepare():
    DATA.mkdir(exist_ok=True)
    if not SRC.exists():
        SRC.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as f:
            SRC.write_bytes(f.read())
    assert hashlib.sha256(SRC.read_bytes()).hexdigest() == SHA
    assert hashlib.sha256((HERE / "ETT-LICENSE").read_bytes()).hexdigest() == LICENSE_SHA
    frame = pd.read_csv(SRC, usecols=["date", "OT"], parse_dates=["date"])
    times = pd.DatetimeIndex(frame.date)
    ts = times.astype("datetime64[s]").astype("int64").to_numpy()
    assert len(ts) == 69680 and (np.diff(ts) == 900).all()
    hr = times.hour + times.minute / 60
    day = times.dayofweek
    calendar = np.stack(
        [
            np.sin(2 * np.pi * hr / 24),
            np.cos(2 * np.pi * hr / 24),
            np.sin(2 * np.pi * day / 7),
            np.cos(2 * np.pi * day / 7),
        ],
        axis=1,
    )
    y = frame["OT"].to_numpy(float).reshape(-1, 1, 8)
    assert np.isfinite(y).all()
    te, mid, ve = (int(p * len(y)) for p in (0.6, 0.7, 0.8))
    mean = y[:te].mean((0, 2))
    std = np.maximum(y[:te].std((0, 2)), 0.001)
    chosen = dict(
        error=select(te, mid, 25), public=select(mid, ve, 12), target=select(ve, len(y), 32)
    )
    starts = ts[::8]
    bounds = (-80.0, 200.0)
    out = dict(
        y=(y - mean[None, :, None]) / std[None, :, None],
        cal=calendar.reshape(-1, 8, 4).mean(1),
        ts=starts,
        dt=np.full(len(y), np.log(2.0)),
        mean=mean,
        std=std,
        cadence=900.0,
        duration=np.full(len(y), 7.0),
        te=te,
        mid=mid,
        ve=ve,
        lo=(bounds[0] - mean) / std,
        hi=(bounds[1] - mean) / std,
    )
    np.savez_compressed(DATA / "ett.npz", **out)
    meta = dict(
        dataset="ETTm1",
        source=dict(
            url=URL,
            sha256=SHA,
            commit=PIN,
            first_download=URL.replace(PIN, "main"),
            license="CC BY-ND 4.0",
            license_sha256=LICENSE_SHA,
            publisher="Haoyi Zhou et al.",
            field="OT",
            bounds=bounds,
            step_minutes=15,
        ),
        raw_records=len(ts),
        first_timestamp=str(times[0]),
        last_timestamp=str(times[-1]),
        valid_windows=len(y),
        windows=dict(training=te, error=mid - te, public=ve - mid, target=len(y) - ve),
        train_mean=mean.tolist(),
        train_sd=std.tolist(),
        starts=chosen,
        times={
            k: [str(pd.Timestamp(int(starts[t]), unit="s")) for t in v] for k, v in chosen.items()
        },
    )
    (DATA / "ett.json").write_text(json.dumps(meta, indent=2), encoding="utf8", newline="\n")
    print("ETTm1", meta["windows"], {k: len(v) for k, v in chosen.items()})


if __name__ == "__main__":
    prepare()
