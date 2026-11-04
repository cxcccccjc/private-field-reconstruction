# Experiment source guide

Let `PROJECT` denote `reproduction/experiment_source/`. The original internal
hierarchy is preserved because drivers locate their dependencies relative to
their own source paths. Restore local scientific inputs under that hierarchy
when rerunning historical suites.

## Main implementation

- `work/comprehensive_completion_20261016/completion_env.py`: permitted server
  input construction, Base/Auxiliary fitting, and public-weight fusion.
- `work/solver_completion_20261015/solver.py`: completed reconstruction solver.
- `outputs/manuscript_20261012/primary_artifact/project/work/upgrade/mechanism.py`:
  report randomization and likelihood routines.
- `outputs/manuscript_20261012/primary_artifact/project/work/upgrade/data_and_prior.py`:
  neural predictor, public training, and rollout.
- `outputs/manuscript_20261012/primary_artifact/project/work/upgrade/author_models.py`:
  author-network loaders and the CPU selective-scan adapter.

The retained method keeps the neural encoding center. Automatic replacement by
persistence at a boundary is a separate diagnostic, implemented in `guard.py`
and `reencode.py`, and is not the default method. The numerical inference runner
uses the retained neural context throughout.

## Suite entry points under PROJECT

| Suite | Source |
|---|---|
| Original primary literature comparison | `outputs/manuscript_20261012/primary_artifact/project/work/next_round/run_main_exact.py` |
| Residual acquisition/reconstruction | `work/residual_primary_20261013/code/run_residual_primary.py` |
| Two-estimator primary comparison | `work/pair_primary_round1/run.py` |
| Completed solver evaluation | `work/solver_completion_20261015/run.py` |
| Confirmation, sensitivity, native timestamps, scale, and transfer | `work/comprehensive_completion_20261016/replay.py` |
| Component ablations | `work/comprehensive_completion_20261016/components.py` |
| Additional measured channels | `work/comprehensive_completion_20261016/channel_validation.py` |
| Forecast misspecification | `work/comprehensive_completion_20261016/forecast_stress.py` |
| Adaptive acquisition attacks | `work/comprehensive_completion_20261016/adaptive_final.py` |
| Computation/reporting costs | `work/comprehensive_completion_20261016/cost_complete.py` |
| Six-condition matched strong controls | `work/c3_matched_controls_20261016/run.py` |
| Public calibration separation | `work/c2_calibration_separation_20261016/experiment.py` |
| Same-selection controls | `work/c2_calibration_separation_20261016/fair_controls.py` |

The public release contains source, not the complete experiment input archive.
Each suite reads its recorded case contract, public policies, report packets,
and/or checkpoints. Inspect the source entry point for the required relative
filenames. Primary literature adapters retain the original author model names.
Diagnostic and development candidates remain distinguishable in their scripts.

## Local data preparation

The original principal preprocessing code is in
`outputs/manuscript_20261012/primary_artifact/project/work/proposal/`.
Additional-channel download/preprocessing routines are under
`work/reviewer_completion_20261015/` and `work/constraint_repair_20261015/`.
Official principal dataset references are in `third_party/datasets.json` at the
repository root. Use the final recorded splits and public policies when
reproducing the paper; earlier exploratory split descriptions do not override
them. The historical large suites were executed on Windows.

## Inputs for independent utility scripts

- `run_numeric_example.py`: a local numerical input archive or extracted project,
  optionally with expected arrays supplied via `--check`.
- `reproduce_tables.py`: a directory with `contract.json`,
  `public_normalization.json`, `execution_manifest.csv`, `predictions/*.npz`,
  `runs.csv`, `cell_means.csv`, and `block_metrics.csv`.
- `paired_bootstrap.py`: `source_main_metrics.csv`,
  `source_additional_ue_metrics.csv`, `resample_block_indices.npz`, and
  `paired_gain_summary.csv` beside the script.
- `figure_source/render.py`: the named CSVs in its `data/` directory, including
  components, timing, confirmation, sensitivity, and native-time summaries.

Saved-prediction recomputation, fixed-network inference replay, and full
training/report regeneration are separate operations. Simulation seeds provide
repeatable experiments; deployed clients require their own fresh randomness.
