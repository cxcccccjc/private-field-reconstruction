# Prediction-Centered Private Field Reconstruction for Mobile Crowdsensing

[中文说明](README.zh-CN.md)

**Public experiment-code repository** for *Prediction-Centered Private Field
Reconstruction for Mobile Crowdsensing*. The proposed method is named **our**
in the manuscript.

The method centers sensing values on a frozen public neural forecast, encodes
complete events through a ten-state local randomizer, and reconstructs fine-time
fields from complementary coarse partitions. Base and auxiliary estimators use
the same reports and a mixture weight calibrated on preceding public data.
The neural forecast remains the encoding center throughout acquisition.

## Installation

Use Python **3.12**. CPU execution is supported.

```bash
git clone https://github.com/cxcccccjc/private-field-reconstruction.git
cd private-field-reconstruction
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_author_sources.py
```

The final command retrieves the pinned author-code dependencies and checks their
contents. TIME-DMF is downloaded from its authors' repository. TTDI source is
included with its MIT notice. For CPU-only Torch, its official CPU wheel index
can be used to install `torch==2.8.0` before the remaining requirements.

## What is included

| Directory | Contents |
|---|---|
| `reproduction/experiment_source/` | Event randomization, public prediction, reconstruction, baseline adapters, primary experiments, ablations, stress, cost, and matched-control/calibration experiments |
| `reproduction/selection_source/` | Candidate grids, public calibration, and solver selection |
| `reproduction/run_numeric_example.py` | Full numerical inference runner accepting a separately supplied local input archive |
| `reproduction/default_context.py` | Retained neural-context selection rule |
| `figure_source/` | Manuscript experimental plotting code and house style |
| `statistics/` | Paired comparison, scalar verification, and conditional information analysis |
| `results/matched_controls/reproduce_tables.py` | Metric/table recomputation from separately supplied predictions |
| `third_party/` | Pinned source references, license notices, and official dataset metadata |

This is a **code-only release**. Sensor records, trained checkpoints, private-report
packets, prediction arrays, experiment result tables, and manuscript files are
not distributed here. Historical source paths are preserved so the recorded
experimental inputs can be restored in their original locations.

## Run an inference example with local inputs

```bash
python reproduction/run_numeric_example.py --input-archive /path/to/numeric_example_project.zip
```

For comparison against separately supplied expected arrays, add
`--check /path/to/arrays.npz`. An extracted project can instead be passed using
`--project-root /path/to/project`. On Windows a short `--extract-dir` can be used.

The runner generates the public neural rollout, simulates events and D10 reports,
fits Base and Auxiliary, and computes the final publicly weighted reconstruction.
It uses a frozen network. Training, calibration, and large-suite execution remain
separate entry points described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Plotting and statistical analysis

After supplying the CSV inputs under `figure_source/data/`:

```bash
python figure_source/render.py
```

The code retains the manuscript palette, panel geometry, legends, and axes.
Times New Roman should be installed to match the original typography. Outputs
are written to `figure_source/figures/`.

After supplying the matched-control prediction directory and metadata:

```bash
python results/matched_controls/reproduce_tables.py --directory /path/to/matched_controls
```

This recomputes the NRMSE, MAE, shape, increment, tail, and physical-error tables.
The `statistics/paired_bootstrap.py` and `statistics/verify_paired_bootstrap.py`
scripts similarly operate on the named local metric CSVs and paired block draws.

The conditional information calculation requires no sensor dataset:

```bash
python statistics/geometry_information.py
python statistics/plot_geometry_information.py
```

## Data and attribution

The principal measured fields are UCI's **Metro Interstate Traffic Volume**,
**Beijing Multi-Site Air Quality**, and **Occupancy Detection**. Crowd acquisition,
participation, and privacy randomization are simulated. Official source pages,
DOIs, and download URLs are in `third_party/datasets.json`.

See [THIRD_PARTY.md](THIRD_PARTY.md) for author-source commits and adapter
boundaries. External software and datasets retain their original terms.
No project-wide reuse license has been selected for the original research code.

