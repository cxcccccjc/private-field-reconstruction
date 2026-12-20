"""Offline preprocessing of two independent public archives. Select by time only."""

import hashlib
import json
from pathlib import Path
import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SOURCES = {
    "power": {
        "url": "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
        "sha256": "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff",
        "file": "household_power_consumption.txt",
        "field": "Global_active_power",
        "bounds": [0.0, 20.0],
        "unit": "kW",
        "step_minutes": 1,
    },
    "jena": {
        "url": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
        "sha256": "63d757501e92284a7de7cdbef0337f03b24e13ead7ac2b5b8c86a18d8e38ba5b",
        "file": "jena_climate_2009_2016.csv",
        "field": "T (degC)",
        "bounds": [-80.0, 80.0],
        "unit": "degrees Celsius",
        "step_minutes": 10,
    },
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hourly(name):
    cfg = SOURCES[name]
    src = HERE / "raw" / (name + ".zip")
    src.parent.mkdir(exist_ok=True)
    if not src.exists():
        with urllib.request.urlopen(cfg["url"], timeout=120) as r:
            src.write_bytes(r.read())
    assert digest(src) == cfg["sha256"], src
    with ZipFile(src) as z, z.open(cfg["file"]) as f:
        if name == "power":
            df = pd.read_csv(f, sep=";", usecols=["Date", "Time", cfg["field"]], na_values=["?"])
            ts = pd.to_datetime(df.Date + " " + df.Time, format="%d/%m/%Y %H:%M:%S")
        else:
            df = pd.read_csv(f, usecols=["Date Time", cfg["field"]], na_values=[-9999])
            ts = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    vals = pd.to_numeric(df[cfg["field"]], errors="raise")
    readings = pd.Series(vals.to_numpy(float), index=pd.DatetimeIndex(ts))
    # Collapse exact duplicate clock stamps. Require a sample at each expected mark.
    step = cfg["step_minutes"]
    regular = readings.groupby(level=0).mean()
    assert (regular.index.minute % step == 0).all() and (regular.index.second == 0).all()
    stats = regular.resample("h").agg(["mean", "count"])
    good = stats["count"] == (60 // step)
    values = stats["mean"].where(good)
    meta = dict(
        raw_records=len(readings),
        duplicated_stamps=len(readings) - len(regular),
        valid_hours=int(good.sum()),
        hours=len(good),
        first_hour=str(values.index[0]),
        last_hour=str(values.index[-1]),
    )
    return values, meta


def calendar(index):
    hour = index.hour
    day = index.dayofweek
    return np.stack(
        [
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * day / 7),
            np.cos(2 * np.pi * day / 7),
        ],
        axis=1,
    )


def select(ts, first, last, cap):
    # Both 64-hour history and 64-hour target must be complete, contiguous and
    # confined to their declared interval. No history reuse in this list.
    eligible = []
    for t in range(first + 8, last - 7):
        if eligible and t - eligible[-1] < 16:
            continue
        if (np.diff(ts[t - 8 : t + 8]) == 8 * 3600).all():
            eligible.append(t)
    indexes = np.linspace(0, len(eligible) - 1, min(cap, len(eligible)), dtype=int)
    return [eligible[i] for i in indexes]


def process(name):
    cfg = SOURCES[name]
    values, meta = hourly(name)
    ts = values.index.astype("datetime64[s]").astype("int64").to_numpy()
    # A raw series is included only as a derived, single-channel hourly record.
    np.savez_compressed(DATA / f"{name}_hourly.npz", time_unix_s=ts, value=values.to_numpy(float))
    M = len(ts) // 8
    yy = values.to_numpy(float)[: 8 * M].reshape(M, 1, 8)
    valid = np.isfinite(yy).all(axis=(1, 2))
    y = yy[valid]
    starts = ts[: 8 * M : 8][valid]
    cal = calendar(values.index)[: 8 * M].reshape(M, 8, 4).mean(1)[valid]
    assert np.all(y >= cfg["bounds"][0]) and np.all(y <= cfg["bounds"][1])
    te, mid, ve = (int(p * len(y)) for p in [0.6, 0.7, 0.8])
    # Retain all complete windows. Omit discontinuities when sampling blocks.
    chosen = dict(
        error=select(starts, te, mid, 25),
        public=select(starts, mid, ve, 12),
        target=select(starts, ve, len(y), 32),
    )
    assert (
        len(chosen["error"]) >= 15 and len(chosen["public"]) >= 8 and len(chosen["target"]) >= 20
    ), chosen
    mean = y[:te].mean((0, 2))
    std = np.maximum(y[:te].std((0, 2)), 0.001)
    lo, hi = cfg["bounds"]
    dt = np.log1p(np.r_[1.0, np.diff(starts) / np.median(np.diff(starts))])
    out = dict(
        y=(y - mean[None, :, None]) / std[None, :, None],
        cal=cal,
        ts=starts,
        dt=dt,
        mean=mean,
        std=std,
        cadence=3600.0,
        duration=np.full(len(y), 7.0),
        te=te,
        mid=mid,
        ve=ve,
        lo=(lo - mean) / std,
        hi=(hi - mean) / std,
    )
    np.savez_compressed(DATA / f"{name}.npz", **out)
    meta.update(
        dataset=name,
        source=cfg,
        valid_windows=len(y),
        windows=dict(training=te, error=mid - te, public=ve - mid, target=len(y) - ve),
        train_mean=mean.tolist(),
        train_sd=std.tolist(),
        starts=chosen,
        times={
            k: [str(pd.Timestamp(int(starts[t]), unit="s")) for t in v] for k, v in chosen.items()
        },
    )
    (DATA / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(name, meta["windows"], {k: len(v) for k, v in chosen.items()}, flush=True)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for key in SOURCES:
        process(key)
