"""Construct aggregate hourly trip-length distributions. No station, route or rider fields are read."""

from pathlib import Path
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import zipfile, io, hashlib, time, json
import numpy as np, pandas as pd

h = Path(__file__).parent / "trips"
h.mkdir(exist_ok=True)


def stream(y, size):
    root = f"https://capitalbikeshare-data.s3.amazonaws.com/{y}-capitalbikeshare-tripdata.zip"

    def part(i):
        a, b = i, min(i + 2**21, size) - 1
        for j in range(5):
            try:
                with urlopen(Request(root, headers={"Range": f"bytes={a}-{b}"}), timeout=60) as r:
                    assert (
                        r.status == 206
                        and r.headers.get("Content-Range") == f"bytes {a}-{b}/{size}"
                    )
                    chunk = r.read()
                    assert len(chunk) == b - a + 1
                return chunk
            except Exception:
                if j == 4:
                    raise
                time.sleep(1)

    with ThreadPoolExecutor(6) as t:
        f = b"".join(t.map(part, range(0, size, 2**21)))
    print(y, hashlib.sha256(f).hexdigest(), flush=True)
    z = zipfile.ZipFile(io.BytesIO(f))
    frames = []
    for k in sorted(z.namelist()):
        if k.startswith(str(y)) and k.endswith("tripdata.csv"):
            df = pd.read_csv(z.open(k), usecols=[0, 1], encoding="latin1")
            assert "Duration" in df.columns[0] and "Start" in df.columns[1]
            frames.append(
                pd.DataFrame(
                    dict(
                        times=pd.to_datetime(
                            df.iloc[:, 1], format="mixed", errors="coerce"
                        ).dt.floor("h"),
                        d=pd.to_numeric(df.iloc[:, 0], errors="coerce").clip(upper=3600),
                    )
                )
            )
            print(k, len(df), flush=True)
    assert len(frames) == 4
    return pd.concat(frames, ignore_index=True), dict(
        year=y, url=root, length=len(f), sha256=hashlib.sha256(f).hexdigest()
    )


def get():
    data, info = zip(*[stream(*z) for z in [(2016, 78230874), (2017, 89576218)]])
    df = pd.concat(data, ignore_index=True)
    size = len(df)
    df = df.dropna()
    df = df[df.d >= 0]
    assert (df.d.values.astype(int) == df.d).all()
    z = df.sort_values(["times", "d"])
    dates = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    sums = z.groupby("times").d.agg(["mean", "size"]).reindex(dates)
    assert sums["size"].sum() == len(z)
    cnt = sums["size"].fillna(0).to_numpy(int)
    d = z.d.to_numpy(np.int16)
    a = dict(
        total=size,
        used=len(z),
        summary=list(info),
        duration_sha256=hashlib.sha256(d.tobytes()).hexdigest(),
    )
    print(a, flush=True)
    if (h / "origin.json").exists():
        assert a == json.loads((h / "origin.json").read_text())
    (h / "origin.json").write_text(json.dumps(a, indent=2))
    np.savez_compressed(h / "hist.npz", cnt=cnt, length=d, mean=sums["mean"].to_numpy(float))


if __name__ == "__main__":
    get()
