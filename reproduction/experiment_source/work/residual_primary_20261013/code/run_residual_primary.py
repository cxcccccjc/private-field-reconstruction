"""Rerun only the primary Ours row with complementary residual-only sensing.

Frozen primary packets, predictions, model policies, source, and baseline results
are read-only. Importing this module does not run a legacy executable. The C1
encoder is loaded as one pure function through its AST, without importing its
experiment driver. Every write stays in the new residual-primary output tree.
"""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[3]
PRIMARY = PROJECT / 'work/retained_paper_dependencies/original_inputs/primary_artifact/project'
ROUND = PRIMARY / 'work/next_round'
UPGRADE = PRIMARY / 'work/upgrade'
C1_SOURCE = PROJECT / 'work/retained_paper_dependencies/review_inputs/supplemental_revision/geometry_clock/run_supplement.py'
OUTPUT = PROJECT / 'outputs/residual_primary_20261013/results'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.path[:0] = [str(PROJECT / 'work/proposal/runtime'),
               str(PROJECT / 'work/proposal/lp_runtime_v117'),
               str(PROJECT / 'work/upgrade/runtime_portable'),
               str(PROJECT / 'work/upgrade/runtime_real'), str(ROUND)]
from round_common import np, torch
from validate_models import WORLDS
from data_and_prior import scene_data
from protocol import draw_records, encode
from inference import fitted_model
from mechanism import GRID, IP, QU, CUTS, ATOMS

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
SCENES = ['beijing', 'metro', 'occupancy']
SEEDS = [101, 211, 307, 401, 503]
PRIOR_SEEDS = {101: 101, 211: 211, 307: 307, 401: 101, 503: 211}
MODEL = json.loads((ROUND / 'frozen_model.json').read_text(encoding='utf-8'))
SPLIT = json.loads((ROUND / 'test_split_lock.json').read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    assert path.resolve().is_relative_to(OUTPUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')


def write_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    assert path.resolve().is_relative_to(OUTPUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_c1_encoder():
    tree = ast.parse(C1_SOURCE.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'generalized_encode']
    assert len(nodes) == 1
    namespace = dict(np=np, GRID=GRID, IP=IP, QU=QU, CUTS=CUTS, ATOMS=ATOMS)
    pure_tree = ast.Module(body=nodes, type_ignores=[])
    exec(compile(pure_tree, str(C1_SOURCE), 'exec'), namespace)
    return namespace['generalized_encode'], hashlib.sha256(ast.dump(nodes[0], include_attributes=False).encode()).hexdigest()


GENERALIZED_ENCODE, ENCODER_AST_SHA256 = load_c1_encoder()


def source_hashes():
    files = list(ROUND.glob('*.py')) + list(UPGRADE.glob('*.py'))
    files += [Path(__file__), C1_SOURCE, ROUND / 'frozen_model.json', ROUND / 'test_split_lock.json']
    files += [PRIMARY / 'work/proposal/data' / f'{scene}_canonical.npz' for scene in SCENES]
    return {str(path.relative_to(PROJECT)): sha(path) for path in sorted(set(files))}


def all_cases():
    return [(scene, seed, block, world) for scene in SCENES for seed in SEEDS
            for block in range(20) for world in range(6)]


def packet_index():
    index = {}
    for scene in SCENES:
        for path in sorted((ROUND / 'results').glob(f'main_{scene}_*/packet_{scene}_*.npz')):
            label = path.stem.removeprefix('packet_')
            assert label not in index, f'Duplicate primary packet: {label}'
            prediction = path.with_name(path.name.replace('packet_', 'predictions_', 1))
            assert prediction.exists(), f'Missing cached prediction: {prediction}'
            index[label] = path
    expected = {'_'.join(map(str, case)) for case in all_cases()}
    assert set(index) == expected, dict(expected=len(expected), found=len(index), missing=sorted(expected-set(index)), extra=sorted(set(index)-expected))
    return index


def preflight():
    assert len(WORLDS) == 6 and all(len(SPLIT[scene]['starts']) == 20 for scene in SCENES)
    assert WORLDS[0] == dict(N=2048, eps=4., rho=.6, alpha=0., attack='positive')
    assert [world['N'] for world in WORLDS] == [2048, 512, 4096, 2048, 2048, 2048]
    assert [world['eps'] for world in WORLDS] == [4., 4., 4., 1., 4., 4.]
    assert [world['rho'] for world in WORLDS] == [.6, .6, .6, .6, .2, .6]
    assert [world['alpha'] for world in WORLDS] == [0., 0., 0., 0., 0., .05]
    index = packet_index()
    datasets = {scene: scene_data(scene) for scene in SCENES}
    for scene in SCENES:
        assert datasets[scene]['hash'] == SPLIT[scene]['dataset_sha256']
    # Read metadata and lock cached assets; do not regenerate a public network.
    assets = {}
    for case in all_cases():
        scene, seed, block, world = case
        label = '_'.join(map(str, case)); path = index[label]
        with np.load(path, allow_pickle=False) as packet:
            assert int(packet['start']) == SPLIT[scene]['starts'][block]
            assert int(packet['prior_seed']) == PRIOR_SEEDS[seed]
            assert int(packet['codec_seed']) == seed + block*41 + world*301
            assert int(packet['ng'].sum()) == WORLDS[world]['N']
        prediction = path.with_name(path.name.replace('packet_', 'predictions_', 1))
        assets[label] = dict(packet=str(path.relative_to(PROJECT)), packet_sha256=sha(path),
                             predictions=str(prediction.relative_to(PROJECT)), predictions_sha256=sha(prediction))
    lock = dict(protocol='primary five-report-seed, twenty-block, six-world rerun of Ours only',
                expected_cases=1800, scenes=SCENES, seeds=SEEDS, public_prior_seed=PRIOR_SEEDS,
                worlds=WORLDS, starts={scene:SPLIT[scene]['starts'] for scene in SCENES},
                residual_policy=dict(views=[0,1], fractions=[.5,.5], symbols=10, full_population_retained=True),
                unchanged='cached public mu/R/pvar/errors; original protected event simulation; original event/codec seeds; complete-event epsilon; frozen decoder and 160 steps; physical clipping',
                baselines='reuse old values; no baseline estimator or public model training is executed',
                event_seed='seed + block*23 + world*101', codec_seed='seed + block*41 + world*301',
                estimator_excludes_truth=True, optimizer_steps=160, threads=dict(torch=2, interop=1, blas=1),
                c1_encoder_ast_sha256=ENCODER_AST_SHA256, source_hashes=source_hashes(),
                frozen_primary_assets=assets, created_unix=time.time())
    old_path = OUTPUT / 'protocol_lock.json'
    if old_path.exists():
        old = json.loads(old_path.read_text(encoding='utf-8'))
        assert old['source_hashes'] == lock['source_hashes'] and old['frozen_primary_assets'] == assets
    else:
        write_json(old_path, lock)
    write_json(OUTPUT / 'preflight.json', dict(pass_all=True, indexed_cases=len(index), dataset_hashes_match=True,
               seeds=SEEDS, prior_seed=PRIOR_SEEDS, worlds=WORLDS, source_hashes=lock['source_hashes'],
               loaded_modules={name:str(sys.modules[name].__file__) for name in ['round_common','common','validate_models','data_and_prior','protocol','inference','mechanism','model_upgrade']},
               no_training=True, no_baseline_execution=True))
    print('PREFLIGHT PASS: 1800 frozen primary cases; cached public contexts; no baseline reruns.', flush=True)
    return index, datasets, lock


def compute_case(case, index, datasets, out):
    scene, seed, block, world_id = case
    label = '_'.join(map(str, case)); path = index[label]; world = WORLDS[world_id]
    with np.load(path, allow_pickle=False) as saved:
        packet = {key:saved[key].copy() for key in saved.files}
    truth = packet['truth']; mu = packet['mu']; data = datasets[scene]
    record_seed = seed + block*23 + world_id*101; coins = int(packet['codec_seed'])
    records = draw_records(truth, mu, data, world, record_seed)
    mixed, _ = GENERALIZED_ENCODE(records, mu, data, packet['R'], world, coins, 'comp', 'mixed')
    matches = {key:bool(np.array_equal(mixed[key], packet[key])) for key in ['counts','rad','centers','ng','views']}
    assert all(matches.values()), (label, matches)
    original = encode(records, mu, data, packet['R'], world, coins, True)
    original_matches = {key:bool(np.array_equal(value, packet[key])) for key,value in zip(['counts','rad','centers','ng','views'],original[:5])}
    assert all(original_matches.values()), (label, original_matches)
    residual, offline = GENERALIZED_ENCODE(records, mu, data, packet['R'], world, coins, 'comp', 'residual')
    assert np.array_equal(residual['ng'], [world['N']//2, world['N']//2])
    assert residual['counts'].shape == (*truth.shape[:2],2,10)
    assert np.all(residual['counts'].sum(-1) == residual['ng'][None,None,:])
    assert residual['symbols'] == 10 and np.array_equal(residual['views'], [0,1])
    # Only private counts and public context enter fitted_model, never truth/events.
    started = time.perf_counter()
    prediction, diagnostic = fitted_model(scene, residual['counts'], mu, residual['rad'], residual['centers'],
        residual['ng'], packet['pvar'], world['eps'], list(residual['views']), packet['errors'], MODEL,
        world['alpha'], seed, symbols=10, steps=160)
    fit_seconds = time.perf_counter()-started
    prediction = np.clip(prediction, data['lo'][:,None,None], data['hi'][:,None,None])
    assert prediction.shape == truth.shape and np.isfinite(prediction).all()
    prediction_path = path.with_name(path.name.replace('packet_', 'predictions_', 1))
    with np.load(prediction_path, allow_pickle=False) as cached:
        assert np.array_equal(cached['truth'], truth) and np.array_equal(cached['mu'], mu)
        cached_mixed = cached['our'].copy()
    error = prediction-truth
    row = dict(scene=scene, seed=seed, prior_seed=int(packet['prior_seed']), block=block,
               start=int(packet['start']), world=world_id, method='our_residual_primary',
               N=world['N'], eps=world['eps'], rho=world['rho'], alpha=world['alpha'], attack=world['attack'],
               rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
               physical_rmse=float(np.sqrt(np.mean((error*data['std'][:,None,None])**2))),
               seconds=fit_seconds, targets=error.size,
               primary_mixed_rmse=float(np.sqrt(np.mean((cached_mixed-truth)**2))))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/f'packet_{label}.npz', counts=residual['counts'], rad=residual['rad'],
        centers=residual['centers'], ng=residual['ng'], views=residual['views'], mu=mu,
        R=packet['R'], pvar=packet['pvar'], errors=packet['errors'], truth=truth,
        start=packet['start'], codec_seed=coins, record_seed=record_seed, prior_seed=packet['prior_seed'],
        honest_active=offline['active_events'], saturated_events=offline['saturated_events'])
    np.savez_compressed(out/f'predictions_{label}.npz', truth=truth, mu=mu,
        our_residual_primary=prediction, primary_mixed_cached=cached_mixed)
    write_json(out/f'diagnostic_{label}.json', dict(case=label, source_packet=str(path.relative_to(PROJECT)),
        source_packet_sha256=sha(path), primary_predictions_sha256=sha(prediction_path),
        mixed_matches_saved_primary=matches, original_encoder_matches_saved_primary=original_matches,
        residual_ng=residual['ng'], fit_diagnostic=diagnostic, estimator_excludes_truth=True,
        baseline_execution=False, cached_mixed_not_refitted=True, optimizer_steps=160, metric=row))
    write_rows(out/f'metric_{label}.csv', [row])
    print('RESIDUAL', label, f'NRMSE={row["rmse"]:.6f}', f'fit={fit_seconds:.2f}s', flush=True)
    return row


def pilot():
    index, datasets, lock = preflight()
    jobs = [(scene,101,0,world) for scene in SCENES for world in [0,5]]
    rows = []; began = time.perf_counter()
    for case in jobs:
        rows.append(compute_case(case,index,datasets,OUTPUT/'pilot'))
        write_rows(OUTPUT/'pilot/metrics.csv',rows)
    stable = source_hashes() == lock['source_hashes']; assert stable
    per_scene = {scene:float(np.mean([row['seconds'] for row in rows if row['scene']==scene])) for scene in SCENES}
    # Four nondefault clean worlds can differ in fit cost. Report a pilot estimate, not an ETA guarantee.
    estimated_cpu = sum(500*next(row['seconds'] for row in rows if row['scene']==scene and row['world']==0)
                       +100*next(row['seconds'] for row in rows if row['scene']==scene and row['world']==5)
                       for scene in SCENES)
    write_json(OUTPUT/'pilot/summary.json',dict(pass_all=True, cases=6, clean_cases=3, attack_cases=3,
        mixed_replay_pass_all=True, finite_decoder_outputs=True, count_totals_full_population=True,
        source_unchanged=stable, wall_seconds=time.perf_counter()-began,
        per_scene_mean_fit_seconds=per_scene, estimated_serial_fit_seconds=estimated_cpu,
        estimate_formula='per scene: 500 clean cases at default-pilot cost +100 contaminated cases at attack-pilot cost',
        limitation='one block/seed per scene and condition; fit time differs across worlds and blocks',
        rows=rows))
    print('PILOT PASS:',len(rows),'cases; serial fit estimate',round(estimated_cpu/3600,2),'hours.',flush=True)


def run(scene, chunk, chunks):
    assert (OUTPUT/'pilot/summary.json').exists()
    summary = json.loads((OUTPUT/'pilot/summary.json').read_text(encoding='utf-8')); assert summary['pass_all']
    index = packet_index(); datasets = {scene:scene_data(scene)}
    lock = json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    assert source_hashes() == lock['source_hashes']
    jobs = [(scene,seed,block,world) for seed in SEEDS for block in range(20) for world in range(6)]
    np.random.default_rng(91217).shuffle(jobs)
    jobs = jobs[chunk::chunks]; out = OUTPUT/f'main_{scene}_{chunk}'; rows=[]; began=time.perf_counter()
    for case in jobs:
        label = '_'.join(map(str,case)); metric = out/f'metric_{label}.csv'
        if metric.exists() and (out/f'predictions_{label}.npz').exists() and (out/f'diagnostic_{label}.json').exists():
            with metric.open(newline='',encoding='utf-8') as handle: rows.extend(list(csv.DictReader(handle)))
        else:
            path=index[label]; locked=lock['frozen_primary_assets'][label]
            assert sha(path)==locked['packet_sha256']
            assert sha(path.with_name(path.name.replace('packet_','predictions_',1)))==locked['predictions_sha256']
            rows.append(compute_case(case,index,datasets,out))
        write_rows(out/'metrics.csv',rows)
        write_json(out/'progress.json',dict(completed_cases=len(rows),expected_cases=len(jobs),last_case=label,
                   wall_seconds=time.perf_counter()-began,chunk=chunk,chunks=chunks))
    stable=source_hashes()==lock['source_hashes'];assert stable
    write_json(out/'completion.json',dict(complete=len(rows)==len(jobs),completed_cases=len(rows),
               expected_cases=len(jobs),source_unchanged=stable,wall_seconds=time.perf_counter()-began,
               scene=scene,chunk=chunk,chunks=chunks,no_baseline_rerun=True))
    print('COMPLETE',scene,chunk,len(rows),'cases',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--run',action='store_true');parser.add_argument('--scene',choices=SCENES)
    parser.add_argument('--chunk',type=int,default=0);parser.add_argument('--chunks',type=int,default=1)
    args=parser.parse_args()
    assert sum([args.preflight,args.pilot,args.run])==1
    if args.preflight:preflight()
    elif args.pilot:pilot()
    else:
        assert args.scene is not None and 0<=args.chunk<args.chunks
        run(args.scene,args.chunk,args.chunks)
