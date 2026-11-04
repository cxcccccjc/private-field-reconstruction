# Third-party source attribution

## TIME-DMF

- Authors' repository: <https://github.com/JLUDhhh/Time-DMF>
- Pinned commit: `81119ed33ff8b0f4c976b87311a9393db2dec5d4`
- Paper: H. Du et al., "Toward Time-Continuous Data Inference in Sparse Urban
  CrowdSensing," AAAI, 2026. DOI: `10.1609/aaai.v40i1.36985`.

This release provides source locations and checksums, and downloads the required
files from the authors' repository. Both the downloaded bytes and the retained
experimental copy are checked; the latter normalizes line endings and adds the
terminal newline present in the original local snapshot. It does not redistribute the TIME-DMF source
inside its Git history or compact example archive. The Mamba file retains its
upstream copyright notice for Tri Dao and Albert Gu. Use of downloaded code is
subject to the applicable upstream terms.

`author_models.py` loads the author architecture and applies the retained CPU
port: optional-import tuple fixes, physical-time broadcasting, and a PyTorch
selective-scan recurrence. The author module is not relabeled as an original
neural architecture of this paper.

## TTDI

- Authors' repository: <https://github.com/fuxiangwan/TTDI>
- Pinned commit: `31e9e689dab00a07ffa1f5dd56ba5edae61118db`
- Paper: "TTDI: Transformer Based Truthful Data Inference in Sparse Mobile
  Crowdsensing," IEEE Transactions on Mobile Computing.
  DOI: `10.1109/TMC.2025.3635141`.
- License: MIT; copyright notice reproduced in `third_party/TTDI-LICENSE`
  and beside the vendored TTDI files.

The adapters retain the temporal/spatial attention branches and load the author
definitions separately from their command-line/environment code. The explicit
single-site feedforward-width adjustment is documented in `author_models.py`.

## Other comparisons

The experiment sources retain the paper-route implementations and adaptations
of PCKV, OSCAR, and NANO, together with scalar, GLS, trend-filtering, and public
prediction controls. The detailed implementation registry is
`reproduction/experiment_source/outputs/manuscript_20261012/primary_artifact/project/work/upgrade/baseline_registry.py`.
Author model names and the comparison privacy conditions are preserved.

The source hashes in `third_party/author_sources.json` identify the exact author
files used. Dataset references are in `third_party/datasets.json`. Each external package,
source file, and dataset retains its own terms; this repository does not
relicense those components.

