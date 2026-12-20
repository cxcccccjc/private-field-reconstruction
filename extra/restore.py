"""Recover evaluation inputs locally from the original, unmodified ETTm1 file."""

import hashlib
import json
from pathlib import Path
import numpy as np
import zipfile
from prepare import prepare

HERE = Path(__file__).resolve().parent


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z}


def original_zip_metadata(path):
    # NumPy zip members record the host OS, even if the array payload is
    # byte-identical. Match the recorded platform in the archive headers.
    with zipfile.ZipFile(path) as z:
        info = z.infolist()
        if all(v.create_system == 0 for v in info):
            return
        start = z.start_dir
    raw = bytearray(path.read_bytes())
    for v in info:
        assert raw[start : start + 4] == b"PK\x01\x02"
        raw[start + 5] = 0
        start += 46 + len(v.filename.encode("utf8")) + len(v.extra) + len(v.comment)
    path.write_bytes(raw)


def restore():
    prepare()
    original_zip_metadata(HERE / "data/ett.npz")
    data = arrays(HERE / "data/ett.npz")
    starts = json.loads((HERE / "data/ett.json").read_text(encoding="utf8"))["starts"]["error"]
    truth = np.asarray([data["y"][t : t + 8].transpose(1, 0, 2) for t in starts])
    banks = {}
    for folder in (HERE / "models").iterdir():
        if not folder.is_dir():
            continue
        mu = np.load(folder / "calibration_forecast.npy", allow_pickle=False)
        errors = truth - mu
        radius = np.maximum(0.15, np.quantile(abs(errors), 0.9, axis=(0, 3)))
        variance = np.maximum(0.03, np.mean(errors**2, axis=(0, 3)))
        dest = folder / "calibration.npz"
        np.savez_compressed(dest, truth=truth, mu=mu, errors=errors, R=radius, pvar=variance)
        original_zip_metadata(dest)
        digest = json.loads((folder / "training.json").read_text(encoding="utf8"))[
            "calibration_sha256"
        ]
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest, (
            "Use the pinned numerical environment"
        )
        banks[int(folder.name.split("_")[-1])] = errors
    n = 0
    for phase in ("public", "target"):
        (HERE / phase).mkdir(exist_ok=True)
        for src in sorted((HERE / "releases" / phase).glob("*.npz")):
            z = arrays(src)
            t = int(z["start"])
            z.update(
                truth=data["y"][t : t + 8].transpose(1, 0, 2),
                history=data["y"][t - 8 : t],
                Persistence=np.full((1, 8, 8), data["y"][t - 1, 0, -1]),
                errors=banks[int(z["seed"])],
            )
            keys = list(z.pop("ordered_keys"))
            tmp = HERE / phase / src.name
            np.savez_compressed(tmp, **{str(k): z[k] for k in keys})
            original_zip_metadata(tmp)
            n += 1
    print("Restored", n, "evaluation inputs from ETTm1")


if __name__ == "__main__":
    restore()
