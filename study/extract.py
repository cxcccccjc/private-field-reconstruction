"""Convert the original measurement and calibration records to portable numeric cases."""

import sys, json, csv, shutil, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
out = here / "data"
out.mkdir(exist_ok=True)
o = root / "outputs"
rep = o / "current_manuscript/reproduction"
c3 = o / "c3_matched_controls_20261016"
c2 = o / "c2_calibration_separation_20261016"
for rel in [
    "public_case_manifest.csv",
    "primary_case_manifest.csv",
    "endpoint_policies.json",
    "primary_split.json",
    "strong_control_grids.json",
]:
    shutil.copyfile(rep / rel, out / rel)
shutil.copyfile(c3 / "public_normalization.json", out / "scaling.json")
bounds = json.loads((out / "scaling.json").read_text())
pol = json.loads((rep / "endpoint_policies.json").read_text())
table = pd.read_csv(c3 / "retained_literature_main_table.csv")
names = dict(zip(table.method, table.label))
src = o / "residual_primary_20261013/data/original_primary_27000_cases.csv"
hist = pd.read_csv(src)
hist = hist[hist.method.isin(names)].copy()
assert len(hist) == 13 * 1800
hist["method"] = hist.method.map(names)
hist = hist.rename(columns=dict(seed="seed", world="cond", eps="eps"))
hist = hist[["scene", "seed", "block", "cond", "start", "eps", "method", "rmse", "mae"]]
hist.to_csv(out / "published_runs.csv.gz", index=False)
hist = hist.groupby(["scene", "cond", "method"])[["rmse", "mae"]].mean()
cond = ["Base", "N512", "N4096", "epsilon1", "rho0.2", "alpha0.05"]
print(table.condition.unique(), flush=True)
for d in table.itertuples():
    if d.label != "our":
        assert abs(hist.loc[(d.dataset, cond.index(d.condition), d.label)].rmse - d.rmse) < 1e-10
audit = []
for phase in ["public", "primary"]:
    banks = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(open(rep / f"{phase}_case_manifest.csv", encoding="utf-8-sig")):
        s = row["scene"]
        e = float(row["epsilon"])
        b = int(row["block"])
        j = int(row.get("report_seed", row["predictor_seed"]))
        key = str(e)
        main = pol[s][key]["primary"]
        name = Path(row["packet"]).stem.replace("packet_", "")
        pth = root / row["packet"]
        a = np.load(pth)
        outdata = {
            k: a[k] for k in ["truth", "mu", "counts", "ng", "rad", "errors", "pvar", "start"]
        }
        outdata.update(block=b, seed=j, eps=e)
        if phase == "primary":
            w = cond.index(row["condition"])
            z = np.load(c3 / f"predictions/{name}.npz")
            sol = np.load(o / f"solver_completion_20261015/original/target/{name}.npz")
            outdata.update(cond=w, record_seed=a["record_seed"], codec_seed=a["codec_seed"])
            for k in ["GLS", "Scalar-D10", "Persistence", "Public bias", "our"]:
                outdata[k] = z[k]
            assert np.allclose(a["truth"], z["truth"]) and np.allclose(
                z["Public forecast"], a["mu"]
            )
            outdata["Base"] = sol["Base"]
            outdata["Auxiliary"] = sol["our-completed-auxiliary"]
            assert np.allclose(sol["our-completed"], z["our"])
        else:
            sol = np.load(c2 / f"public/{s}_{j}_{b}_{key}.npz")
            outdata.update(
                cond=3 if e == 1 else 0,
                Base=sol["Base"],
                Auxiliary=sol[main["partner"] + "::" + main["config"]["id"]],
            )
        assert np.allclose(sol["truth"], a["truth"])
        assert np.all(a["views"] == [0, 1]) and np.all(a["rad"][:, :, 0] == a["rad"][:, :, 1])
        assert np.all(a["counts"].sum(-1) == a["ng"])
        blend = outdata["Base"] + main["weight"] * (outdata["Auxiliary"] - outdata["Base"])
        if "our" in outdata:
            np.testing.assert_allclose(blend, outdata["our"], atol=1e-7)
        else:
            outdata.update(our=blend)
        for k, v in outdata.items():
            banks[s][k].append(v)
        audit.append([s, phase, name, hashlib.sha256(pth.read_bytes()).hexdigest()])
    for s, m in banks.items():
        for k, ls in m.items():
            if len(set(v.shape for v in ls if hasattr(v, "shape"))) > 1:
                print("shapes", s, k, set(v.shape for v in ls))
        dat = {k: np.array(v) for k, v in m.items()}
        for k in ["counts", "ng"]:
            dat[k] = dat[k].astype("int16")
        print(s, phase, len(dat["seed"]), dat["errors"].shape, flush=True)
        np.savez_compressed(out / f"{phase}_{s}.npz", **dat)
pd.DataFrame(audit, columns=["scene", "phase", "case", "source_packet_sha256"]).to_csv(
    out / "source.csv", index=False
)
