"""Frozen public two-estimator policy on all 1,800 original primary cases.

Only the selected auxiliary estimator is newly fitted. All acquisition,
public context, original our predictions, and literature rows stay frozen.
Outputs are isolated from the manuscript and earlier research evidence.
"""
from pathlib import Path
import argparse, contextlib, hashlib, importlib.util, json, os, sys, time

sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/pair_primary_round1'
sp = importlib.util.spec_from_file_location('frozen_pair_exploration', ROOT / 'work/residual_selection_budget14_20261015/explore.py')
x = importlib.util.module_from_spec(sp)
sys.modules[sp.name] = x
sp.loader.exec_module(x)
np, q, u, e, t, d = x.np, x.q, x.u, x.e, x.t, x.d
SCENES = ['beijing', 'metro', 'occupancy']
SEEDS = [101, 211, 307, 401, 503]
WORLD_NAMES = ['Base', 'N512', 'N4096', 'epsilon1', 'rho0.2', 'alpha0.05']
PRIMARY = ROOT / 'outputs/residual_primary_20261013'
PAPER = ROOT / 'outputs/manuscript_signed_v2_20261014'
BOUNDS = {}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    p = Path(p)
    assert p.resolve().is_relative_to(OUT.resolve())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=d.p.json_default), encoding='utf-8')


def packet(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def label(case):
    return '_'.join(map(str, case))


def cases():
    return [(s, z, b, w) for s in SCENES for z in SEEDS for b in range(20) for w in range(6)]


def index():
    result = {}
    for p in sorted((PRIMARY / 'results').glob('main_*/packet_*.npz')):
        key = p.stem.removeprefix('packet_')
        assert key not in result
        result[key] = p
    assert set(result) == {label(c) for c in cases()}
    return result


def selected_policies():
    pair = read(x.OUT / 'pair_refinement/chosen.json')['policies']
    previous = read(x.OUT / 'previous_chosen.json')['policies']
    candidate = read(q.OUT / 'chosen.json')['policies']
    controls = read(q.OUT / 'controls_chosen.json')['policies']
    result = {}
    for sc in SCENES:
        result[sc] = {}
        for eps in [1., 4.]:
            key = str(eps)
            p = dict(pair[sc][key]); method = p['partner']
            if method == t.METHOD:
                config = controls[sc][key][method]
            elif method.startswith('previous'):
                config = previous[sc][key][method]
            else:
                config = candidate[sc][key][method]
            result[sc][key] = dict(p, config=config)
    return result


def dependencies():
    paths = {Path(__file__).resolve()}
    for mod in list(sys.modules.values()):
        name = getattr(mod, '__file__', None)
        if name:
            p = Path(name).resolve()
            if p.is_relative_to(ROOT) and p.suffix == '.py' and p.is_file() and not any('runtime' in v or 'dependencies' in v for v in p.parts):
                paths.add(p)
    paths.update([x.OUT / 'pair_refinement/chosen.json', x.OUT / 'previous_chosen.json',
                  q.OUT / 'chosen.json', q.OUT / 'controls_chosen.json',
                  d.p.ROUND / 'frozen_model.json', d.p.ROUND / 'test_split_lock.json'])
    return sorted(paths)


def register():
    assert not (OUT / 'contract.json').exists(), 'Already registered; use check instead.'
    original = read(PRIMARY / 'results/protocol_lock.json')
    paths = index(); assets = {}
    for case in cases():
        sc, se, b, wi = case; p = paths[label(case)]; pk = packet(p)
        world = original['worlds'][wi]
        assert int(pk['ng'].sum()) == world['N']
        assert np.array_equal(pk['ng'], [world['N']//2]*2)
        assert np.all(pk['counts'].sum(-1) == pk['ng'])
        assert pk['counts'].shape[-2:] == (2, 10)
        assert int(pk['start']) == original['starts'][sc][b]
        assert int(pk['prior_seed']) == original['public_prior_seed'][str(se)]
        pred = p.with_name(p.name.replace('packet_', 'predictions_', 1))
        assets[label(case)] = dict(packet=str(p.relative_to(ROOT)), packet_hash=sha(p),
            predictions=str(pred.relative_to(ROOT)), predictions_hash=sha(pred))
    contract = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        task='First full primary comparison of the frozen public two-estimator fusion',
        total_cases=1800, scenes=SCENES, seeds=SEEDS, blocks=20, worlds=original['worlds'],
        world_names=WORLD_NAMES, starts=original['starts'], policies=selected_policies(),
        hypothesis='Keep acquisition and original our, and improve reconstruction by a fixed public mixture with one auxiliary estimator.',
        unchanged='Same released D10 reports, centers/radii, public predictors, normalization, event budgets, repetitions, references, and original literature adaptations.',
        new_execution='Only fit the publicly selected auxiliary on all 1800 cases. Reuse original our; compute frozen-weight fusion and half-weight control arithmetically.',
        population_adapter='Set u.N=sum(ng) in a process-local context for all 1/N prior terms and q numerical scaling, then restore it. No inherited file is modified. Counts/likelihood already use sum(ng). Fixed numerical refinement scales in other solvers remain unchanged.',
        transfer='One partner and weight per scene/epsilon, inherited from N2048/rho0.6/alpha0 public calibration. Transfer to N512/N4096, rho0.2 and alpha0.05 without reselecting any policy.',
        attack='Original our retains its frozen contamination handling. The auxiliary remains its original clean-channel fit on attacked counts. This first round measures robustness transfer without adding a new attack defense.',
        inference_allowlist=u.ALLOWLIST,
        evaluation='Per-execution NRMSE and MAE; average five repetitions within each reference block before paired block comparisons. Scene-condition means use 20 blocks; macro relative gains weight 18 cells equally.',
        statistical_scope='Paired descriptive evaluation on existing development reference fields, not a blind temporal replication. Shared reference blocks across conditions are not independent samples.',
        decision_guide=dict(purpose='Provisional engineering triage, not a publication/acceptance guarantee',
            advance_if='All three scene-average NRMSEs improve, at least 15/18 NRMSE cells improve, and no NRMSE cell worsens by more than 2%.',
            component_value='Report whether fusion beats its partner alone and a fixed half mixture; do not describe the best post-hoc test policy as deployed.',
            safety='Report each attack cell separately and all MAE regressions; no main-paper replacement in this round.'),
        privacy='Post-processing of identical releases with independent public calibration; event-level epsilon-LDP and communication unchanged.',
        preserved_manuscript={str(p.relative_to(ROOT)):sha(p) for p in PAPER.rglob('*') if p.is_file() and p.suffix in ['.tex','.pdf','.bib']},
        baseline_source=str((PRIMARY/'analysis/combined_primary_metrics.csv').relative_to(ROOT)),
        baseline_hash=sha(PRIMARY/'analysis/combined_primary_metrics.csv'),
        dependency_hashes={str(p.relative_to(ROOT)):sha(p) for p in dependencies()},
        assets=assets)
    save(OUT/'contract.json', contract)
    print('REGISTERED: 1800 cases, frozen policies, same acquisition, 13 retained literature rows.', flush=True)


def check(full=False):
    c = read(OUT/'contract.json')
    assert all(sha(ROOT/p) == h for p,h in c['dependency_hashes'].items())
    assert sha(ROOT/c['baseline_source']) == c['baseline_hash']
    if full:
        for a in c['assets'].values():
            assert sha(ROOT/a['packet']) == a['packet_hash']
            assert sha(ROOT/a['predictions']) == a['predictions_hash']
        assert all(sha(ROOT/p) == h for p,h in c['preserved_manuscript'].items())
    return c


def bounds(sc):
    if sc not in BOUNDS:
        data = d.p.scene_data(sc)
        BOUNDS[sc] = dict(lo=data['lo'].copy(), hi=data['hi'].copy(), std=data['std'].copy())
    return BOUNDS[sc]


@contextlib.contextmanager
def population(n):
    before = u.N
    u.N = int(n)
    try:
        yield
    finally:
        u.N = before


def fit_aux(inp, eps, policy):
    # Strict API: no reference field, raw event, active count, or true rho/alpha.
    assert set(inp) == set(u.ALLOWLIST)
    n = int(np.sum(inp['ng']))
    with population(n):
        z = u.design(inp, eps)
        method, cfg = policy['partner'], policy['config']
        if method == t.METHOD:
            pred, _, diag = t.fit(z, cfg)
        elif method.startswith('previous'):
            pred, diag = x.previous_fit(z, cfg, eps)
        else:
            pred, diag = q.fit(z, cfg, eps)
    return np.clip(pred, inp['lo'][:,None,None], inp['hi'][:,None,None]), diag


def infer_inputs(sc, pk):
    b = bounds(sc)
    return {k:(b[k] if k in ['lo','hi'] else pk[k]) for k in u.ALLOWLIST}


def validate():
    c = check(); rows = []
    for sc in SCENES:
        for eps in [1.,4.]:
            case = [sc,211,0,eps]
            pk = packet(x.src('public',case)); inp = {k:pk[k] for k in u.ALLOWLIST}
            policy = c['policies'][sc][str(eps)]
            started=time.perf_counter(); pred, diag = fit_aux(inp,eps,policy)
            sec=time.perf_counter()-started
            ref=packet(x.OUT/'public_predictions'/f'{q.label(case)}.npz')[policy['partner']]
            delta=float(np.max(abs(pred-ref)))
            assert delta<1e-10,(sc,eps,delta)
            # Changing target/hidden-event fields cannot enter the adapter.
            poison=dict(pk,truth=np.full_like(pk['truth'],1e30),honest_active=np.array(-1))
            clean=infer_inputs(sc,pk); bad=infer_inputs(sc,poison)
            assert all(np.array_equal(clean[k],bad[k]) for k in clean)
            # The covariance prior must scale as 1/N; use same probabilities.
            with population(2048): z0=u.design(inp,eps)
            twice={k:v.copy() for k,v in inp.items()};twice['counts']*=2;twice['ng']*=2
            with population(4096): z2=u.design(twice,eps)
            assert np.max(abs(z0['freq']-z2['freq']))==0
            assert np.max(abs(z0['prior_P']-2*z2['prior_P']))<1e-12
            if policy['partner'] in ['candidate','candidate_NLL']:
                with population(2048): w0=q.make_window(z0,0,policy['config'],eps)
                with population(4096): w2=q.make_window(z2,0,policy['config'],eps)
                assert np.max(abs(w0['P']-2*w2['P']))<1e-12
            assert u.N==2048
            rows.append(dict(scene=sc,eps=eps,partner=policy['partner'],max_difference=delta,seconds=sec,
                target_excluded=True,prior_population_scaling_pass=True))
    save(OUT/'validation.json',dict(status='PASS',checks=rows))
    print('VALIDATION PASS: six original public outputs match; target exclusion and 1/N scaling verified.',flush=True)


def compute(case,c):
    sc,se,b,wi=case; key=label(case); dest=OUT/'results'/f'{key}.json'
    if dest.exists():
        assert dest.with_suffix('.npz').exists()
        return
    asset=c['assets'][key];pk=packet(ROOT/asset['packet']);old=packet(ROOT/asset['predictions'])
    assert np.array_equal(pk['truth'],old['truth']) and np.array_equal(pk['mu'],old['mu'])
    world=c['worlds'][wi];policy=c['policies'][sc][str(float(world['eps']))]
    inp=infer_inputs(sc,pk)
    started=time.perf_counter();aux,diag=fit_aux(inp,world['eps'],policy);sec=time.perf_counter()-started
    our=old['our_residual_primary'];delta=aux-our
    started=time.perf_counter();fusion=our+policy['weight']*delta;mixsec=time.perf_counter()-started
    preds={'our':our,'pair_partner':aux,'pair_half':our+.5*delta,'public_pair':fusion}
    result=[];truth=pk['truth'];bd=bounds(sc)
    for method,pred in preds.items():
        assert pred.shape==truth.shape and np.isfinite(pred).all()
        assert (pred>=bd['lo'][:,None,None]-1e-10).all() and (pred<=bd['hi'][:,None,None]+1e-10).all()
        err=pred-truth
        result.append(dict(method=method,**t.metric(pred,truth),physical_rmse=float(np.sqrt(np.mean((err*bd['std'][:,None,None])**2)))))
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest.with_suffix('.npz'),truth=truth,**preds)
    save(dest,dict(case=list(case),start=int(pk['start']),prior_seed=int(pk['prior_seed']),
        world=world,choice=policy,aux_seconds=sec,mixture_seconds=mixsec,diagnostic=diag,results=result))


def run(chunk,chunks):
    c=check();assert read(OUT/'validation.json')['status']=='PASS'
    started=time.perf_counter();jobs=cases()[chunk::chunks]
    for i,case in enumerate(jobs):
        compute(case,c)
        if (i+1)%10==0:print('PROGRESS',chunk,i+1,len(jobs),label(case),flush=True)
    save(OUT/f'worker_{chunk}.json',dict(complete=True,cases=len(jobs),seconds=time.perf_counter()-started))
    print('COMPLETE',chunk,len(jobs),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','validate','pilot','run','check'])
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1)
    a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='validate':validate()
    elif a.mode=='check':check(full=True);print('ALL FROZEN INPUTS AND MANUSCRIPT UNCHANGED',flush=True)
    elif a.mode=='pilot':
        c=check();assert read(OUT/'validation.json')['status']=='PASS'
        for sc in SCENES:
            for wi in range(6):
                compute((sc,101,0,wi),c)
                print('PILOT',sc,wi,flush=True)
    else:run(a.chunk,a.chunks)
