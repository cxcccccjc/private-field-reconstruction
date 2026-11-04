"""Register external evaluation before downloading or inspecting its outcomes."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/reviewer_completion_20261015'
DATASETS = {
    'air_italy': dict(source_scene='beijing', uci_id=360, title='Air Quality',
        variable='NO2(GT)', units='microgram/m3', physical_bounds=[0,1000],
        page='https://archive.ics.uci.edu/dataset/360/air+quality',
        download='https://archive.ics.uci.edu/static/public/360/air%2Bquality.zip',
        doi='10.24432/C59K5F', missing_value=-200),
    'traffic_la': dict(source_scene='metro', uci_id=157, title='Dodgers Loop Sensor',
        variable='count', units='vehicles/5min', physical_bounds=[0,10000],
        page='https://archive.ics.uci.edu/dataset/157/dodgers+loop+sensor',
        download='https://archive.ics.uci.edu/static/public/157/dodgers%2Bloop%2Bsensor.zip',
        doi='10.24432/C51P50', missing_value=-1),
    'co2_room': dict(source_scene='occupancy', uci_id=864, title='Room Occupancy Estimation',
        variable='S5_CO2', units='ppm', physical_bounds=[0,10000],
        page='https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation',
        download='https://archive.ics.uci.edu/static/public/864/room%2Boccupancy%2Bestimation.zip',
        doi='10.24432/C5P605', missing_value=None),
}

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    path = OUT/'contract.json'
    if not path.exists():
        save(path, dict(
            registered_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            scope='Reviewer-requested supplemental experiments; prior manuscripts and raw results remain read-only.',
            datasets=DATASETS, downloaded_or_inspected_before_registration=False,
            selection_basis='Public dataset descriptions only; distinct source environments from all three original fields.',
            exposure='No use found in searched project experiment scripts/contracts. No claim about unrelated projects or third-party prior use.',
            source_model='002 public-weight fusion: unchanged D10 encoder, clock estimator, field reconstruction, candidate library and public weight rule.',
            split='Chronological valid eight-observation windows: first50% train, next20% public calibration, last30% locked targets. No target imputation. Timestamp/missingness eligibility only.',
            grouping='Sort unique timestamps; keep groups of eight finite observations with within-group gaps <=2 times median cadence. No 1600-window subsampling. Target and public episodes contain eight such windows; reject episode/history spans with a gap >4 times the median window-start cadence.',
            evaluation_blocks='Up to20 non-overlapping target episodes per dataset, deterministic equally spaced selection over all eligible starts, never selected by values or errors. If fewer than20 eligible, use all and report limitation.',
            initial_history='Eight strictly preceding public reference windows per episode, identical permission for every method; no target-window truth during rollout or fitting.',
            calibration='First half of public region for 8-step rollout errors and 90% radius; second half for up to8 nonoverlapping policy-selection episodes. Errors truth-minus-forecast; R>=.15,pvar>=.03.',
            predictors=dict(seeds=[101,211], steps=500, batch=24, learning_rate=.002, architecture='Original TimePrior and original scene-specific absolute/residual mode, one target channel.'),
            reports=dict(repetitions=[0,1], N=2048, rho=.6, alpha=0., epsilons=[1.,4.], windows=8, query_nodes=8, seed_root=2026101518),
            our_selection='Same seven inherited per-source-scene/epsilon auxiliary configurations; choose partner and weight on public cases using mean squared error + .05*Base_public_MSE*w^2, with closed-form clipped weight. Freeze before test access.',
            controls='Base, selected auxiliary, Scalar-D10, Scalar-D6, independently public-selected GLS160 and GLS-refined; public forecast and public bias; PCKV-GRR+public-prior (4/7 cells selected on public). No D4 or half-weight comparison.',
            baseline_selection='Use original Scalar and GLS candidate grids, selected by public mean episode NRMSE, same public selection episodes and repetitions. Refined GLS uses exactly its selected objective/configuration and a fixed solver recipe. PCKV 4/7 chosen only on public outcomes.',
            fairness='All D10 decoders see identical counts and authorized public context. Scalar-D6/PCKV use exclusive alternate encodings of the same raw events at the same epsilon. Neither raw truth nor hidden event metadata enters any estimator.',
            old_gls_check='First20 chronological confirmation episodes, priors101/211, report repeats0/1, epsilon1/4, three original scenes:480 paired inputs; keep old GLS configuration and objective. Reuse cached our/Base/control outputs; refine only GLS.',
            solver='Same objective and initialization covariance as original GLS. Compare160-step Adam to deterministic multi-start L-BFGS-B with exact autograd gradient (maxiter800,ftol1e-12,gtol1e-8); choose by objective only. No global-optimum claim.',
            primary='Equal-weight mean of six dataset x epsilon relative reductions in mean episode NRMSE, our versus Base. Secondary paired contrasts: strong controls, auxiliary, public-only and PCKV.',
            statistics='Aggregate predictor/report repeats within each temporal episode. Circular moving-block paired bootstrap L=4,20000 replicates; sensitivities L=1,2,8; same sampled indices for all methods/budgets. Keep all registered cells. These intervals remain conditional on the three new environments and finite records.',
            practical='Report overall and per-dataset effects with intervals; a positive point estimate alone is not confirmation. No requirement to win every condition; no adaptive stopping based on signs.',
            secondary='Strict-GLS objective/gradient/compute diagnostics; native public-only bridge and explicit stress specifications from existing results; isolated end-to-end timing and a rerunnable minimal reproduction.',
            unchanged_version='outputs/current_manuscript',
            original_protocol_sha=digest(ROOT/'outputs/confirmation_hour1_20261015/contract.json'),
            original_style_sha=digest(ROOT/'outputs/current_manuscript/figure_code/style_contract.json'),
        ))
    for key, meta in DATASETS.items():
        dest = OUT/'external/raw'/f'{key}.zip'
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            request = urllib.request.Request(meta['download'],headers={'User-Agent':'Academic reproducibility data download'})
            with urllib.request.urlopen(request, timeout=45) as response:
                payload=response.read()
            with zipfile.ZipFile(__import__('io').BytesIO(payload)) as z:
                assert z.testzip() is None
                members=z.namelist()
            dest.write_bytes(payload)
            save(dest.with_suffix('.json'),dict(source=meta, downloaded_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                bytes=len(payload),sha256=digest(dest),members=members, target_outcomes_not_inspected=True,
                license_note='Official pages state CC BY4.0; Air Quality also contains a research-only notice. Retain attribution; raw files are not redistributed in final bundle.'))
        print(key, dest.stat().st_size, 'bytes; archive downloaded, outcomes not inspected', flush=True)
