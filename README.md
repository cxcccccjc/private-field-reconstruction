# PCFR

**Reconstructing Time-Varying Fields From Locally Private Mobile Crowdsensing Reports**

[中文说明](README.zh-CN.md) · [Experiment guide](docs/experiments.md) · [Sources and attribution](docs/sources.md)

Prediction-centered field reconstruction (PCFR) estimates a time-varying field from irregular observations. In each window, every registered device sends one randomized report, including devices with no measurement. Staggered partitions encode sampling times. Signed keys encode deviations from a forecast shared by the devices and the server.

The server estimates sampling patterns from key frequencies and reconstructs the field from signed counts. It can test for a local departure when a window closes and refine the curve at the end of an episode.

## Run an example

Use Python 3.12. The device example requires only the standard library. It enumerates the allowed messages and checks their conditional probabilities and both moment identities.

```bash
git clone https://github.com/cxcccccjc/private-field-reconstruction.git
cd private-field-reconstruction
python study/device_example.py
```

For a complete synthetic example, install the numerical dependencies in a fresh virtual environment.

```bash
python -m pip install -r requirements-core.txt
python examples/reconstruct.py
python -m unittest discover -s tests -v
```

The example simulates a site with 2,048 device slots, eight calibration episodes and two test episodes. It uses a fixed analytic forecast and a privacy budget of 1. The code generates signed reports, removes the test observations from the estimator input, fits the two estimators on public episodes, and evaluates simultaneous bounds for 19 intervals in both directions. Its RMSE describes the synthetic example only.

## Implementation

| Component | Entry point |
| --- | --- |
| Single-device encoding and count aggregation | [study/device_example.py](study/device_example.py) |
| Event simulation and randomized reports | [study/records.py](study/records.py) · [study/signed.py](study/signed.py) |
| Public calibration and temporal reconstruction | [study/context.py](study/context.py) · [study/field.py](study/field.py) |
| Local departures and report replacement | [study/certify.py](study/certify.py) · [study/exact.py](study/exact.py) |
| Neural forecast and comparison methods | [engine/](engine/) · [study/channels.py](study/channels.py) |
| Independent replays and paired comparisons | [study/independent.py](study/independent.py) · [study/analysis.py](study/analysis.py) |
| Source transfer and delayed reference data | [external/](external/) · [extra/](extra/) · [study/delay.py](study/delay.py) |
| Verification of reported results | [study/check_claims.py](study/check_claims.py) · [audit/](audit/) |

## Reproduce the experiments

This repository distributes source code. The two examples above run without research data or trained weights. The full experiments require the separate numerical bundle containing the registered inputs, reference results, and model checkpoints. Its identifiers and the commands for each experiment are in the [experiment guide](docs/experiments.md).

The comparison covers TIME-DMF, TTDI, OSCAR, PCKV-GRR, PCKV-UE, OUE, HR and Subset. The acquisition process is simulated on measured reference series. Device participation and the randomized reports are simulated.

The implementation supports research and numerical evaluation. Authenticated transmission slots, network metadata protection and privacy accounting across repeated releases are deployment responsibilities.
