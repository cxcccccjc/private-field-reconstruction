"""Six-state scalar residual control on the frozen epsilon=2/4 episodes.

Active keys are the first and second half-window; the third key is null.
Each key has +/- states. One scalar correction per site/window is retained.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('retained_budget2', ROOT/'work/residual_minimal_budget2_20261014/run_budget2.py')
r = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = r
spec.loader.exec_module(r)
c, p, np = r.c, r.p, r.np
c.torch.set_num_threads(1)
OUT = ROOT/'outputs/residual_d6_20261014'
SCENES = r.SCENES
EPSILONS = [2., 4.]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=p.json_default), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths = [Path(__file__), Path(r.__file__), Path(c.__file__), p.C1_SOURCE]
    paths += [ROOT/rel for rel in r.source_hashes()]
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(paths))}


def cases(phase):
    return [[sc, se, block, eps] for sc in SCENES for eps in EPSILONS
            for se in ([211, 307] if phase == 'public' else [101, 211])
            for block in range(8 if phase == 'public' else 20)]


def label(case):
    sc, se, block, eps = case
    return f'{sc}_{se}_{block}_eps{int(eps)}'


def source_packet(phase, case):
    sc, se, block, eps = case
    directory = r.OUT if eps == 2. else c.OUT
    wi = 3 if eps == 2. else 0
    return directory/f'{phase}_packets'/f'{sc}_{se}_{block}_{wi}.npz'


def candidates(scene):
    return c.candidates(scene, 'Scalar-D6')


def register():
    r.check_sources()
    assert c.sources() == read(c.OUT/'contract.json')['source_hashes']
    original = [source_packet(phase, case) for phase in ['public', 'test'] for case in cases(phase)]
    original += [r.OUT/'analysis/case_metrics.csv', r.OUT/'analysis/summary.csv',
                 r.OUT/'chosen.json', c.OUT/'chosen.json']
    original += list((r.OUT/'analysis').glob('predictions_*.npz'))
    jobs = [dict(case=case, choice=choice) for case in cases('public') for choice in candidates(case[0])]
    contract = dict(method='Scalar-D6', alphabet=['early+', 'early-', 'late+', 'late-', 'null+', 'null-'],
        private_time_partition='early: 0 <= u < 0.5; late: 0.5 <= u <= 1; split fixed before validation',
        cohort='One population cohort as in Scalar-D4; no extra release or message.',
        decoder='One common correction delta per site/window. Exact six-category scalar NLL with the original public quadratic penalty; delta in [-R,R]; 80 derivative bisections.',
        masses='Estimate early/late/null masses by constrained multinomial MLE on sign-pair sums. Only privatized reports enter this estimate.',
        guarantee='q=1/(exp(epsilon)+5), lambda=1-6q; every event-conditional output probability lies in [q, exp(epsilon)*q].',
        unchanged='public neural context, R, pvar, candidate centers/strengths, physical output bounds, underlying events, repetitions and block splits',
        condition=dict(N=2048, rho=.6, alpha=0., epsilons=EPSILONS, scalar_parameters_per_site_window=1),
        public_cases=cases('public'), test_cases=cases('test'), jobs=jobs,
        public_candidate_fits=960, test_fits=240,
        selection='Minimum mean public NRMSE on 8 earlier blocks x 2 repetitions, independently for scene/budget; original 10 candidates, candidate-id tie break.',
        seed_policy='Use matched epsilon=2/4 source event and codec seeds; identical latent sign and retention coin streams to Scalar-D4; uniform replacement ranges over 6 symbols.',
        reuse='All our, Scalar-D10, Scalar-D4 and GLS comparisons are copied from the verified epsilon=2/4 evidence.',
        axes=dict(task_type='regression', evidence_type='baseline', failure_mode='unfair-comparison', stage='planning'),
        source_hashes=sources(), original_artifact_hashes={str(path.relative_to(ROOT)): sha(path) for path in original})
    assert len(contract['public_cases']) == 96 and len(contract['test_cases']) == 240 and len(jobs) == 960
    dest = OUT/'contract.json'
    if dest.exists():
        assert read(dest) == contract
    else:
        save(dest, contract)
    print('REGISTERED 960 public fits; 240 new Scalar-D6 test fits', flush=True)


def check_sources():
    assert sources() == read(OUT/'contract.json')['source_hashes']


def encode(rec, mu, R, eps, coins, bins=2):
    C, T, N = rec['A'].shape
    D = 2*(bins+1)
    result = np.empty((C, T, D), dtype=np.int64)
    rng = np.random.default_rng(coins+417)
    lam = (np.exp(eps)-1)/(np.exp(eps)+D-1)
    for ci, ti in np.ndindex(C, T):
        active, u = rec['A'][ci, ti], rec['u'][ci, ti]
        center = np.interp(u, c.m.GRID, mu[ci, ti])
        residual = np.where(active, np.clip((rec['y'][ci, ti]-center)/R[ci, ti], -1, 1), 0.)
        key = np.where(active, np.minimum((u*bins).astype(int), bins-1), bins)
        latent = 2*key+(rng.random(N) >= (1+residual)/2).astype(int)
        released = np.where(rng.random(N) < lam, latent, rng.integers(0, D, N))
        result[ci, ti] = np.bincount(released, minlength=D)
    assert np.all(result.sum(-1) == N)
    return result


def pair_mass_mle(counts, eps):
    D = counts.shape[-1]
    J = D//2
    q = 1/(np.exp(eps)+D-1)
    lam = 1-D*q
    pair_counts = counts.reshape(*counts.shape[:-1], J, 2).sum(-1)
    freq = pair_counts/pair_counts.sum(-1, keepdims=True)
    floor = 2*q
    fixed = np.zeros_like(freq, dtype=bool)
    for _ in range(J):
        available = 1-floor*fixed.sum(-1, keepdims=True)
        denom = np.where(fixed, 0., freq).sum(-1, keepdims=True)
        assert np.all(denom > 0)
        proposal = freq*available/denom
        probabilities = np.where(fixed, floor, proposal)
        violations = (~fixed) & (proposal < floor)
        if not violations.any():
            break
        fixed |= violations
    assert np.all(probabilities >= floor-1e-14)
    assert np.max(abs(probabilities.sum(-1)-1)) < 1e-12
    masses = np.maximum((probabilities-floor)/lam, 0.)
    masses /= masses.sum(-1, keepdims=True)
    return masses


def scalar_arrays(packet, counts, eps, choice):
    R = packet['rad'][:, :, 0]
    N = counts.sum(-1)
    assert np.all(N == 2048)
    D = counts.shape[-1]
    masses = pair_mass_mle(counts, eps)
    q = 1/(np.exp(eps)+D-1)
    lam = 1-D*q
    a = np.repeat(q+lam*masses/2, 2, axis=-1)
    b = np.repeat(lam*masses/(2*R[..., None]), 2, axis=-1)
    b[..., 1::2] *= -1
    b[..., -2:] = 0.
    freq = counts/N[..., None]
    var = np.broadcast_to(packet['pvar'], R.shape)
    prior = np.zeros_like(R) if choice['base'] == 'zero' else packet['errors'].mean(axis=(0, 3))
    prior = np.clip(prior, -R, R)
    weight = choice['scale']/(N*var)
    return R, a, b, freq, prior, weight, masses


def scalar(packet, counts, eps, choice):
    R, a, b, freq, prior, weight, masses = scalar_arrays(packet, counts, eps, choice)
    def derivative(delta):
        law = a+b*delta[..., None]
        return -(freq*b/np.maximum(law, 1e-15)).sum(-1)+weight*(delta-prior)
    lo, hi = -R.copy(), R.copy()
    for _ in range(80):
        mid = (lo+hi)/2
        positive = derivative(mid) > 0
        hi = np.where(positive, mid, hi)
        lo = np.where(positive, lo, mid)
    delta = (lo+hi)/2
    law = a+b*delta[..., None]
    assert np.min(law) > 0 and np.max(abs(law.sum(-1)-1)) < 1e-12
    diag = dict(max_interior_gradient=float(np.max(abs(derivative(delta))*(abs(delta) < R-1e-9))),
                minimum_probability=float(law.min()), constant_correction=True, scalar_parameters=1,
                masses_min=float(masses.min()), masses_sum_error=float(np.max(abs(masses.sum(-1)-1))))
    return packet['mu']+delta[..., None], diag


def prepare():
    check_sources()
    ds = {sc: p.scene_data(sc) for sc in SCENES}
    public_starts = read(c.PUBLIC/'contract.json')['public_starts']
    checks = []
    for phase in ['public', 'test']:
        for case in cases(phase):
            sc, se, block, eps = case
            dest = OUT/f'{phase}_packets'/f'{label(case)}.npz'
            original = c.s.load_npz(source_packet(phase, case))
            d = ds[sc]
            assert d['hash'] == p.SPLIT[sc]['dataset_sha256']
            assert max(public_starts[sc])+8 <= d['ve'] <= min(p.SPLIT[sc]['starts'])
            starts = public_starts[sc] if phase == 'public' else p.SPLIT[sc]['starts']
            assert int(original['start']) == starts[block]
            wi = 3 if eps == 2. else 0
            world = dict(p.WORLDS[wi], eps=eps)
            record_seed, coins = se+23*block+wi*101, se+41*block+wi*301
            rec = p.draw_records(original['truth'], original['mu'], d, world, record_seed)
            R = original['rad'][:, :, 0]
            d4 = encode(rec, original['mu'], R, eps, coins, bins=1)
            assert np.array_equal(d4, original['counts4'])
            d10, _ = p.GENERALIZED_ENCODE(rec, original['mu'], d, R, world, coins, 'comp', 'residual')
            assert np.array_equal(d10['counts'], original['counts'])
            counts = encode(rec, original['mu'], R, eps, coins, bins=2)
            packet = {k: original[k] for k in ['mu', 'rad', 'pvar', 'errors', 'truth', 'lo', 'hi', 'start']}
            packet.update(counts6=counts, eps=np.array(eps), record_seed=np.array(record_seed), codec_seed=np.array(coins))
            dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest, **packet)
            checks.append(dict(phase=phase, case=case, D4_exact=True, D10_exact=True,
                chronological_split=True, all_six_states_observed=bool((counts.sum((0, 1)) > 0).all())))
        print('PREPARED', phase, len(cases(phase)), flush=True)
    save(OUT/'packet_checks.json', checks)


def validate_math():
    from scipy.optimize import minimize_scalar
    check_sources()
    equivalence = []
    for sc in SCENES:
        for eps in EPSILONS:
            z = c.s.load_npz(source_packet('public', [sc, 211, 0, eps]))
            for choice in [dict(base='zero', scale=0.), dict(base='public_bias', scale=4.)]:
                pred, diag = scalar(z, z['counts4'], eps, choice)
                reference, _ = c.scalar(z, eps, choice, 'Scalar-D4')
                diff = float(np.max(abs(pred-reference)))
                assert diff < 1e-10
                equivalence.append(dict(scene=sc, eps=eps, choice=choice, max_error=diff))
    solver_checks = []
    for sc in SCENES:
        for eps in EPSILONS:
            z = c.s.load_npz(OUT/'public_packets'/f'{label([sc,211,0,eps])}.npz')
            for choice in [dict(base='zero', scale=0.), dict(base='public_bias', scale=16.)]:
                pred, diag = scalar(z, z['counts6'], eps, choice)
                R, a, b, freq, prior, weight, masses = scalar_arrays(z, z['counts6'], eps, choice)
                for ci in range(R.shape[0]):
                    for ti in [0, 7]:
                        aa, bb, ff = a[ci,ti], b[ci,ti], freq[ci,ti]
                        def objective(delta):
                            return -float((ff*np.log(aa+bb*delta)).sum())+float(weight[ci,ti]*(delta-prior[ci,ti])**2/2)
                        opt = minimize_scalar(objective, bounds=(-R[ci,ti], R[ci,ti]), method='bounded', options=dict(xatol=1e-12))
                        assert opt.success
                        best = min(objective(opt.x), objective(-R[ci,ti]), objective(R[ci,ti]))
                        delta = pred[ci,ti,0]-z['mu'][ci,ti,0]
                        excess = float(objective(delta)-best)
                        assert abs(excess) < 1e-9
                        # Independent KKT checks for the sign-pair mass maximum-likelihood fit.
                        q = 1/(np.exp(eps)+5); lam = 1-6*q
                        pairfreq = z['counts6'][ci,ti].reshape(3,2).sum(-1)/2048
                        probabilities = 2*q+lam*masses[ci,ti]
                        gradient = pairfreq/probabilities
                        active = masses[ci,ti] > 1e-10
                        lagrange = gradient[active].mean()
                        assert np.max(abs(gradient[active]-lagrange)) < 1e-10
                        assert not (~active).any() or np.max(gradient[~active]-lagrange) < 1e-10
                        solver_checks.append(dict(scene=sc, eps=eps, objective_gap=excess, scalar_converged=True, mass_KKT=True))
    privacy = []
    for eps in EPSILONS:
        q = 1/(np.exp(eps)+5); lam = 1-6*q
        probabilities = q+lam*np.eye(6)
        ratio = float((probabilities.max(0)/probabilities.min(0)).max())
        assert np.max(abs(probabilities.sum(-1)-1)) < 1e-14
        assert abs(np.log(ratio)-eps) < 1e-12
        privacy.append(dict(eps=eps, q=q, lambda6=lam, max_log_probability_ratio=float(np.log(ratio)),
                            lambda4=float((np.exp(eps)-1)/(np.exp(eps)+3))))
    save(OUT/'mechanism_checks.json', dict(status='PASS', D4_equivalence=equivalence,
         independent_scalar_solver=solver_checks, privacy_channel=privacy,
         guarantee_scope='Numerical checks support implementation; complete-event LDP follows analytically from each output probability in [q,exp(eps)*q].'))
    print('MATH CHECKS PASS', len(equivalence), 'D4 equivalences;', len(solver_checks), 'independent scalar/KKT checks', flush=True)


def fitting(z, eps, choice):
    start = time.perf_counter()
    # Inference receives no raw events, latent time keys or reference target.
    inputs = {k: z[k] for k in ['mu', 'rad', 'pvar', 'errors']}
    pred, diag = scalar(inputs, z['counts6'], eps, choice)
    pred = np.clip(pred, z['lo'][:,None,None], z['hi'][:,None,None])
    error = pred-z['truth']
    return pred, dict(rmse=float(np.sqrt((error*error).mean())), mae=float(abs(error).mean()),
                      seconds=time.perf_counter()-start), diag


def public():
    check_sources()
    assert read(OUT/'mechanism_checks.json')['status'] == 'PASS'
    jobs = read(OUT/'contract.json')['jobs']
    cache = {}
    for idx, job in enumerate(jobs):
        dest = OUT/'public_results'/f'{idx:04d}.json'
        if dest.exists() and dest.with_suffix('.npz').exists():
            continue
        key = label(job['case'])
        if key not in cache:
            cache[key] = c.s.load_npz(OUT/'public_packets'/f'{key}.npz')
        pred, metrics, diag = fitting(cache[key], job['case'][3], job['choice'])
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest.with_suffix('.npz'), prediction=pred)
        save(dest, dict(index=idx, **job, metrics=metrics, diagnostic=diag))
        if (idx+1)%160 == 0:
            print('PUBLIC', idx+1, '/', len(jobs), flush=True)


def select():
    import pandas as pd
    jobs = read(OUT/'contract.json')['jobs']
    assert len(list((OUT/'public_results').glob('*.json'))) == len(jobs)
    rows = []
    for idx, job in enumerate(jobs):
        z = read(OUT/'public_results'/f'{idx:04d}.json')
        assert z['case'] == job['case'] and z['choice'] == job['choice']
        sc, seed, block, eps = z['case']
        rows.append(dict(scene=sc, seed=seed, block=block, eps=eps, candidate=z['choice']['id'], **z['metrics']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'public_metrics.csv', index=False)
    scores = df.groupby(['scene','eps','candidate']).agg(rmse=('rmse','mean'), n=('rmse','size')).reset_index()
    assert (scores.n == 16).all()
    selected = {}
    for (sc, eps), group in scores.groupby(['scene','eps']):
        win = group.sort_values(['rmse','candidate']).iloc[0]
        selected.setdefault(sc,{})[str(eps)] = next(x for x in candidates(sc) if x['id'] == win.candidate)
    scores.to_csv(OUT/'public_scores.csv', index=False)
    selection = dict(public_only=True, policies=selected, candidate_fits=960)
    if (OUT/'chosen.json').exists():
        assert read(OUT/'chosen.json') == selection
    else:
        save(OUT/'chosen.json', selection)
    print('POLICIES FROZEN', json.dumps(selected), flush=True)


def test():
    check_sources()
    selected = read(OUT/'chosen.json')['policies']
    policy_hash = sha(OUT/'chosen.json')
    for idx, case in enumerate(cases('test')):
        dest = OUT/'test_results'/f'{label(case)}.json'
        if dest.exists() and dest.with_suffix('.npz').exists():
            continue
        sc, seed, block, eps = case
        z = c.s.load_npz(OUT/'test_packets'/f'{label(case)}.npz')
        choice = selected[sc][str(eps)]
        pred, metrics, diag = fitting(z, eps, choice)
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest.with_suffix('.npz'), prediction=pred)
        save(dest, dict(case=case, method='Scalar-D6', choice=choice, metrics=metrics,
                        diagnostic=diag, policy_sha256=policy_hash))
        if (idx+1)%40 == 0:
            print('TEST', idx+1, '/', 240, flush=True)
    assert sha(OUT/'chosen.json') == policy_hash


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register','prepare','check','public','select','test','all'])
    args = ap.parse_args()
    if args.mode == 'register': register()
    elif args.mode == 'prepare': prepare()
    elif args.mode == 'check': validate_math()
    elif args.mode == 'public': public()
    elif args.mode == 'select': select()
    elif args.mode == 'test': test()
    else:
        began = time.time()
        register(); prepare(); validate_math(); public(); select(); test(); check_sources()
        save(OUT/'execution_complete.json', dict(complete=True, public_fits=960, test_fits=240,
            elapsed_seconds=time.time()-began))
        print('COMPLETE', time.time()-began, flush=True)
