"""Extend the frozen minimal-residual comparison to epsilon=2.

Original code, public contexts, epsilon=1 evidence, and epsilon=4 results are
read-only. The new experiment replaces epsilon=1 in the old low-budget slot;
its event and random-number seeds are unchanged. Only epsilon changes.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
BASE_SCRIPT = ROOT / 'work/manuscript_residual_20261013/run_minimal_controls.py'
spec = importlib.util.spec_from_file_location('frozen_minimal_controls', BASE_SCRIPT)
c = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = c
spec.loader.exec_module(c)
np, torch, p = c.np, c.torch, c.p
torch.set_num_threads(1)
OLD = c.OUT
OUT = ROOT / 'outputs/residual_minimal_budget2_20261014'
SCENES = c.SCENES
METHODS = ['our', 'Scalar-D10', 'Scalar-D4', 'GLS']
EPS = 2.0
SOURCE_WORLD = 3


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, obj):
    path = Path(path)
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=p.json_default), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths = {Path(__file__), BASE_SCRIPT, Path(c.o.__file__), Path(c.s.__file__),
             Path(p.__file__), p.C1_SOURCE, p.ROUND/'frozen_model.json', p.ROUND/'test_split_lock.json'}
    paths.update(p.ROUND.glob('*.py'))
    paths.update(p.UPGRADE.glob('*.py'))
    return {str(q.relative_to(ROOT)): sha(q) for q in sorted(paths)}


def label(case):
    return '_'.join(map(str, case))


def cases(phase):
    if phase == 'public':
        return [case for case in read(OLD/'contract.json')['public_cases'] if case[3] == SOURCE_WORLD]
    return [[sc, se, b, SOURCE_WORLD] for sc in SCENES for se in [101, 211] for b in range(20)]


def register():
    assert c.sources() == read(OLD/'contract.json')['source_hashes']
    pub = cases('public')
    test = cases('test')
    jobs = [dict(case=case, method=method, choice=choice)
            for case in pub for method in c.METHODS for choice in c.candidates(case[0], method)]
    assert len(pub) == 48 and len(test) == 120 and len(jobs) == 1792
    old_files = [OLD/'chosen.json', OLD/'contract.json', OLD/'public_scores.csv']
    for phase in ['public', 'test']:
        for case in cases(phase):
            old_files.append(OLD/f'{phase}_packets'/f'{label(case)}.npz')
    for sc, se, b, _ in test:
        key = f'{sc}_{se}_{b}_0'
        old_files.append(OLD/'test_packets'/f'{key}.npz')
        for method in c.METHODS:
            old_files += [OLD/'test_results'/f'{key}_{method}{suffix}' for suffix in ['.json', '.npz']]
    contract = dict(epsilon=EPS, source_world=SOURCE_WORLD, methods=METHODS,
        condition=dict(N=2048, rho=.6, alpha=0., G=2, D10=10, D4=4, fractions=[.5, .5]),
        public_cases=pub, test_cases=test, jobs=jobs,
        public_candidate_fits=len(jobs), test_case_method_results=len(test)*len(METHODS),
        public_selection='Original candidate sets; mean public NRMSE on 8 preceding blocks x 2 repetitions; deterministic candidate-id tie break.',
        our_policy='Frozen first-version fitted_model, unchanged model config, 160 updates, original per-case report-only rank/base rule.',
        seed_policy='Retain original epsilon=1 slot: record=seed+23*block+3*101; codec=seed+41*block+3*301. Replace epsilon by 2 only.',
        comparison='our, Scalar-D10 and GLS see the exact same D10 counts; D4 encodes identical underlying events in an exclusive alternative execution.',
        epsilon4='Reuse original per-case predictions and exact metrics, without re-selection or rerunning the full epsilon=4 experiment.',
        public_test_separation='Original chronological public and test blocks, frozen public neural predictors and public normalization.',
        source_hashes=source_hashes(), original_artifact_hashes={str(q.relative_to(ROOT)): sha(q) for q in sorted(set(old_files))})
    dest = OUT/'contract.json'
    if dest.exists():
        assert read(dest) == contract, 'Contract has changed.'
    else:
        save(dest, contract)
    print('REGISTERED', len(jobs), 'public fits;', len(test)*4, 'test results', flush=True)


def check_sources():
    assert source_hashes() == read(OUT/'contract.json')['source_hashes']


def prepare():
    check_sources()
    datasets = {sc: p.scene_data(sc) for sc in SCENES}
    public_starts = read(c.PUBLIC/'contract.json')['public_starts']
    checks = []
    for phase in ['public', 'test']:
        for case in cases(phase):
            sc, se, b, wi = case
            dest = OUT/f'{phase}_packets'/f'{label(case)}.npz'
            if dest.exists():
                continue
            old = c.s.load_npz(OLD/f'{phase}_packets'/f'{label(case)}.npz')
            d = datasets[sc]
            assert d['hash'] == p.SPLIT[sc]['dataset_sha256']
            expected_start = public_starts[sc][b] if phase == 'public' else p.SPLIT[sc]['starts'][b]
            assert int(old['start']) == expected_start
            assert max(public_starts[sc])+8 <= d['ve'] <= min(p.SPLIT[sc]['starts'])
            oldworld = dict(p.WORLDS[wi])
            world = dict(oldworld, eps=EPS)
            record_seed = se+b*23+wi*101
            codec_seed = se+b*41+wi*301
            rec = p.draw_records(old['truth'], old['mu'], d, oldworld, record_seed)
            rec2 = p.draw_records(old['truth'], old['mu'], d, world, record_seed)
            assert rec.keys() == rec2.keys()
            assert all(np.array_equal(rec[k], rec2[k]) for k in rec)
            R = old['rad'][:, :, 0]
            original, _ = p.GENERALIZED_ENCODE(rec, old['mu'], d, R, oldworld, codec_seed, 'comp', 'residual')
            for k in ['counts', 'rad', 'centers', 'ng', 'views']:
                assert np.array_equal(original[k], old[k]), (phase, case, k)
            original4 = c.encode4(rec, old['mu'], R, oldworld['eps'], codec_seed)
            assert np.array_equal(original4, old['counts4'])
            packet, _ = p.GENERALIZED_ENCODE(rec, old['mu'], d, R, world, codec_seed, 'comp', 'residual')
            for k in ['mu', 'truth', 'pvar', 'errors', 'start', 'lo', 'hi']:
                packet[k] = old[k]
            packet.update(R=R, counts4=c.encode4(rec, old['mu'], R, EPS, codec_seed),
                          epsilon=np.array(EPS), record_seed=np.array(record_seed), codec_seed=np.array(codec_seed))
            assert packet['counts'].shape[-2:] == (2, 10)
            assert np.array_equal(packet['ng'], [1024, 1024])
            assert np.all(packet['counts'].sum(-1) == packet['ng'][None, None, :])
            assert np.all(packet['counts4'].sum(-1) == 2048)
            dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest, **packet)
            checks.append(dict(phase=phase, case=case, original_D10_exact=True, original_D4_exact=True,
                               events_identical_after_budget_change=True, chronological_split=True))
        print('PREPARED', phase, len(cases(phase)), flush=True)
    if checks:
        save(OUT/'packet_checks.json', checks)
    assert len(list((OUT/'public_packets').glob('*.npz'))) == 48
    assert len(list((OUT/'test_packets').glob('*.npz'))) == 120
    save(OUT/'packets_complete.json', dict(public_cases=48, test_cases=120, epsilon=EPS))


def fit_our(sc, packet, eps, seed):
    start = time.perf_counter()
    pred, diag = p.fitted_model(sc, packet['counts'], packet['mu'], packet['rad'], packet['centers'],
        packet['ng'], packet['pvar'], eps, list(packet['views']), packet['errors'], p.MODEL,
        0., seed, symbols=10, steps=160)
    pred = np.clip(pred, packet['lo'][:, None, None], packet['hi'][:, None, None])
    err = pred-packet['truth']
    assert pred.shape == packet['truth'].shape and np.isfinite(pred).all()
    return pred, dict(rmse=float(np.sqrt(np.mean(err*err))), mae=float(abs(err).mean()),
                      seconds=time.perf_counter()-start), diag


def smoke():
    check_sources()
    policies = read(OLD/'chosen.json')['policies']
    checks = []
    for sc in SCENES:
        key = f'{sc}_101_0_0'
        packet = c.s.load_npz(OLD/'test_packets'/f'{key}.npz')
        for method in METHODS:
            if method == 'our':
                pred, metrics, diag = fit_our(sc, packet, 4., 101)
                gold = packet['our']
            else:
                pred, metrics, diag = c.fitting(sc, packet, 4., method, policies[sc]['4.0'][method])
                gold = c.s.load_npz(OLD/'test_results'/f'{key}_{method}.npz')['prediction']
            diff = float(np.max(abs(pred-gold)))
            assert diff < 1e-8, (sc, method, diff)
            checks.append(dict(scene=sc, method=method, epsilon=4., max_prediction_difference=diff))
            print('REPRODUCED', sc, method, diff, flush=True)
    save(OUT/'epsilon4_reproduction_check.json', dict(status='PASS', checks=checks))


def run_public(chunk, chunks):
    check_sources()
    jobs = read(OUT/'contract.json')['jobs']
    for idx in range(chunk, len(jobs), chunks):
        job = jobs[idx]
        dest = OUT/'public_results'/f'{idx:05d}.json'
        if dest.exists() and dest.with_suffix('.npz').exists():
            continue
        z = c.s.load_npz(OUT/'public_packets'/f'{label(job["case"])}.npz')
        pred, metrics, diag = c.fitting(job['case'][0], z, EPS, job['method'], job['choice'])
        assert np.isfinite(pred).all()
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest.with_suffix('.npz'), prediction=pred)
        save(dest, dict(index=idx, **job, epsilon=EPS, metrics=metrics, diagnostic=diag))
        print('PUBLIC', idx, label(job['case']), job['method'], metrics['rmse'], flush=True)
    save(OUT/f'public_worker_{chunk}.json', dict(complete=True, chunks=chunks))


def select():
    import pandas as pd
    check_sources()
    jobs = read(OUT/'contract.json')['jobs']
    files = sorted((OUT/'public_results').glob('*.json'))
    assert len(files) == len(jobs)
    rows = []
    for idx, path in enumerate(files):
        r = read(path)
        assert r['index'] == idx and all(r[k] == jobs[idx][k] for k in ['case', 'method', 'choice'])
        sc, se, b, wi = r['case']
        rows.append(dict(scene=sc, seed=se, block=b, source_world=wi, eps=EPS,
                         method=r['method'], candidate=r['choice']['id'], **r['metrics']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'public_metrics.csv', index=False)
    scores = df.groupby(['scene', 'eps', 'method', 'candidate']).agg(rmse=('rmse', 'mean'), n=('rmse', 'size')).reset_index()
    assert (scores.n == 16).all()
    chosen = {}
    for (sc, eps, method), sub in scores.groupby(['scene', 'eps', 'method']):
        win = sub.sort_values(['rmse', 'candidate']).iloc[0]
        choice = next(x for x in c.candidates(sc, method) if x['id'] == win.candidate)
        chosen.setdefault(sc, {}).setdefault(str(eps), {})[method] = choice
    obj = dict(public_only=True, epsilon=EPS, policies=chosen,
               selection_case_count=48, candidate_fit_count=1792)
    dest = OUT/'chosen.json'
    if dest.exists():
        assert read(dest) == obj
    else:
        save(dest, obj)
    scores.to_csv(OUT/'public_scores.csv', index=False)
    print('PUBLIC POLICIES FROZEN', json.dumps(chosen), flush=True)


def run_test(chunk, chunks):
    check_sources()
    policy_path = OUT/'chosen.json'
    policies = read(policy_path)['policies']
    policy_hash = sha(policy_path)
    jobs = [(case, method) for case in cases('test') for method in METHODS]
    for case, method in jobs[chunk::chunks]:
        sc, se, b, wi = case
        dest = OUT/'test_results'/f'{label(case)}_{method}.json'
        if dest.exists() and dest.with_suffix('.npz').exists():
            continue
        z = c.s.load_npz(OUT/'test_packets'/f'{label(case)}.npz')
        if method == 'our':
            choice = dict(frozen_model=p.MODEL[sc], optimizer_steps=160)
            pred, metrics, diag = fit_our(sc, z, EPS, se)
        else:
            choice = policies[sc][str(EPS)][method]
            pred, metrics, diag = c.fitting(sc, z, EPS, method, choice)
        assert np.isfinite(pred).all()
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest.with_suffix('.npz'), prediction=pred)
        save(dest, dict(case=case, method=method, epsilon=EPS, choice=choice,
                        metrics=metrics, diagnostic=diag, policy_sha256=policy_hash))
        print('TEST', label(case), method, metrics['rmse'], flush=True)
    assert sha(policy_path) == policy_hash
    save(OUT/f'test_worker_{chunk}.json', dict(complete=True, chunks=chunks))


def parallel_stage(stage, workers):
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)
    processes = []
    streams = []
    for chunk in range(workers):
        stream = (logs/f'{stage}_{chunk}.log').open('w', encoding='utf-8')
        streams.append(stream)
        command = [sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), stage,
                   '--chunk', str(chunk), '--chunks', str(workers)]
        processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)))
    try:
        while any(proc.poll() is None for proc in processes):
            failed = [proc.returncode for proc in processes if proc.poll() not in [None, 0]]
            if failed:
                raise RuntimeError(f'{stage} worker failed: {failed}')
            done = len(list((OUT/f'{stage}_results').glob('*.json')))
            print('PROGRESS', stage, done, 'results;', sum(proc.poll() is None for proc in processes), 'workers active', flush=True)
            time.sleep(10)
        assert all(proc.returncode == 0 for proc in processes)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for stream in streams:
            stream.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'prepare', 'smoke', 'public', 'select', 'test', 'execute'])
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--chunks', type=int, default=8)
    args = ap.parse_args()
    if args.mode == 'register': register()
    elif args.mode == 'prepare': prepare()
    elif args.mode == 'smoke': smoke()
    elif args.mode == 'public': run_public(args.chunk, args.chunks)
    elif args.mode == 'select': select()
    elif args.mode == 'test': run_test(args.chunk, args.chunks)
    else:
        began = time.time()
        check_sources()
        assert read(OUT/'epsilon4_reproduction_check.json')['status'] == 'PASS'
        assert read(OUT/'packets_complete.json')['test_cases'] == 120
        parallel_stage('public', args.chunks)
        select()
        parallel_stage('test', args.chunks)
        check_sources()
        save(OUT/'execution_complete.json', dict(complete=True, elapsed_seconds=time.time()-began,
             public_fits=len(list((OUT/'public_results').glob('*.json'))),
             test_fits=len(list((OUT/'test_results').glob('*.json')))))
        print('COMPLETE', time.time()-began, flush=True)
