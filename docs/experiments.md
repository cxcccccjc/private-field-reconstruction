# Reproducing the numerical experiments

Use a fresh environment with 64-bit Python 3.12. The CPU analysis requires NumPy, SciPy and pandas. The neural experiments additionally use PyTorch and einops. The requirements files pin the versions used for the numerical checks.

## Inputs

The public repository contains code, tests and documentation. The paper experiments use an accompanying numerical archive. The data-free example is available in [examples/reconstruct.py](../examples/reconstruct.py).

| Accepted archive | SHA-256 |
| --- | --- |
| `PCFR_inputs.zip` | `32b9d8949f67098c434540b373555e3a664e8e0633257e690242b053ba97a638` |
| `PCFR_Reproduction.zip` | `fa43a13c7a650704052e73b5117b7aaeba60abe1f841c001f4f7ef56dce8c8cb` |

The archives contain identical numerical inputs. Use one of the two. The preparation script checks the archive digest, copies only registered data and reference files, and installs the execution code from the checkout. Each run must use a new directory. A short local path is convenient on Windows.

```bash
python -m pip install -r requirements-core.txt
python prepare.py ../PCFR_inputs.zip ../pcfr-run
cd ../pcfr-run
python verify_replay.py --manifest
python -I study/check_claims.py
python -I audit/check_order.py
python -I audit/check_alarms.py
python audit/recheck_fields.py
python run_replay.py
```

The initial manifest describes the fresh run directory. Verify it before executing the analyses. Use Python with assertions enabled. The default run restores the ETTm1 arrays, recalculates summary statistics and paired intervals, runs the channel and estimator checks, and compares 28 generated tables with the supplied reference files. Results are written to `study/results` and `paper/tab`. Hardware timings vary by platform.

The field check refits the forward and temporal estimates for 100 cases per primary field at a privacy budget of 1. It compares both estimates and the fused reconstruction against the saved arrays, and independently redraws the first and last case for each field.

The numerical checks are independent of the upstream neural model downloads. After the default run, the transfer audits can also be executed offline.

```bash
python external/audit.py
python extra/audit.py
```

## Regeneration

Install the full dependencies from the repository root before creating another fresh run.

```bash
python -m pip install -r requirements.txt
python prepare.py ../PCFR_inputs.zip ../pcfr-refit
cd ../pcfr-refit
python run_replay.py --regenerate --sample
python verify_replay.py
```

The regeneration path retains the archived scores in `released-results`, reconstructs the reports, repeats low-budget estimation and public selection, and runs the matched comparisons, ablations, stress tests and interval analyses. The sample option refits 18 single-key cases from the stored public weights. The comparison script checks numerical arrays and unrounded scores. It uses absolute and relative tolerances of 1e-10 for floating-point tables and checks integer counts exactly. It excludes timing measurements and experiments using separately cached results.

The following options are available inside a prepared directory. Use separate fresh directories for independent refits. Operations that fetch pinned model code or retrieve external measurements require network access.

| Command | Scope |
| --- | --- |
| `python run_replay.py --classic 4` | Repeat 1,800 historical single-key cases with four workers. |
| `python run_replay.py --adapters sample --jobs 4` | Check a subset of the original baseline adapters. Select `all` for the complete run. |
| `python run_replay.py --oscar cpu --jobs 4` | Refit the OSCAR configurations with site-specific random draws. |
| `python run_replay.py --trips --jobs 4` | Retrieve and process the Capital Bikeshare trip data locally. |
| `python run_replay.py --delayed` | Refit the delayed-reference evaluation from the public sources. |
| `python external/rerun.py ../weather-power --workers 4` | Refit the Jena and household electricity comparisons. |
| `python extra/rerun.py ../oil --workers 4` | Refit the ETTm1 comparison. |

Trip and delayed-reference scores are read from the archive unless their corresponding option is selected. Source-specific conditions and links are in [sources.md](sources.md).

## Code and data layout

The shared [engine](../engine/) is installed into the three execution directories by [config/sources.json](../config/sources.json). This preserves the relative paths used by the original evaluation. The numerical records retain their registered digests. [source_checks.py](../source_checks.py) records the correspondence between the original Python digests and the distributed versions for modules included in the study ledgers. Numerical inputs and downloaded dependencies are checked against the original digests.

The data arrays use episode, site, window and query axes. A count tensor has two views and ten signed categories per site-window, including the two signs for the null key. Field reconstruction uses key frequencies and signed differences. The interval test operates directly on the counts. Simulated events and target measurements are available to the acquisition and scoring stages.

## Main comparisons

For each field, the primary comparison chooses the competing configuration with the lowest mean NRMSE over six equally weighted settings. PCFR uses a configuration selected on public data. The matched-estimator comparison at a privacy budget of 1 is a separate experiment.

| Field | Best published comparison over six settings | Mean NRMSE reduction | Matched comparison at budget 1 |
| --- | --- | ---: | ---: |
| Traffic volume | PCKV-UE with a matched estimator | 6.17% | 2.62% |
| Air quality | PCKV-UE with a matched estimator | 7.76% | 3.62% |
| Indoor carbon dioxide | Subset | 16.02% | 2.70% |

The matched column compares against the best of the three matched alternatives over twelve replays. The underlying measurements are observed reference series. Acquisition, nonparticipation, report randomization and replacements are simulated.
