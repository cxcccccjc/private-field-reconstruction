"""Ours-only pure residual supplement; every legacy source/result is read-only.

Scientific helpers are loaded as definitions. No legacy main/driver is invoked.
Reports retain every registered participant: G=2, fractions=.5/.5, D=10.
"""
from pathlib import Path
import argparse, ast, csv, hashlib, importlib.util, json, os, sys, time, types
from dataclasses import dataclass

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT/'outputs/residual_supplement_20261013'
PRIMARY_RUNNER = PROJECT/'work/residual_primary_20261013/code/run_residual_primary.py'
spec = importlib.util.spec_from_file_location('residual_primary_definitions', PRIMARY_RUNNER)
pr = importlib.util.module_from_spec(spec); sys.modules[spec.name] = pr; spec.loader.exec_module(pr)
np, torch = pr.np, pr.torch
from mechanism import GRID, IP, QU, CUTS, ATOMS, clock_estimate, law
from model_upgrade import covariance_calibration
from inference import fitted_model, previous_model
from validate_models import public_assets
from experiment_io import query_times

BLOCKS = [2,6,10,14,18]; SEEDS = [101,211]; EPS = [1.,4.]
CBLOCKS = [0,4,8,12,16]; CWORLDS = [0,1,3,4]; PREFIXES = [1,2,4,8]
ATTACKS = ['positive','negative','empty','influence-high','influence-low',
           'own-sensor-mimic-shift','own-sensor-influence-high','own-sensor-influence-low']
STRESSES = [dict(name='bounded-noise-.1',sensor_sigma=.1),
            dict(name='outside-Bernstein',sampling='skew'),
            dict(name='value-dependent-participation',sampling='value',sensor_sigma=.1),
            dict(name='public-center-shift',context='shift'),
            dict(name='missing-public-history',context='no-history')]
STRESS_SOURCE = PROJECT/'work/next_round/stress/run_stress.py'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path=Path(path); assert path.resolve().is_relative_to(OUTPUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=pr.json_default),encoding='utf-8')


def write_rows(path, rows):
    path=Path(path); assert path.resolve().is_relative_to(OUTPUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def load_helpers():
    wanted={'PublicContext','OwnReports','OwnActiveSensors','own_active_sensors',
            'own_sensor_field','own_reports','replace_own','_constant','decode_our',
            'public_precision','influence_codes','attack','stable_seed','bad_ids',
            'generate','no_history_forecast'}
    tree=ast.parse(STRESS_SOURCE.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
    assert {n.name for n in nodes}==wanted
    mod=types.ModuleType('frozen_stress_definitions');sys.modules[mod.__name__]=mod
    mod.__dict__.update(np=np,torch=torch,dataclass=dataclass,hashlib=hashlib,
        GRID=GRID,IP=IP,QU=QU,ATOMS=ATOMS,N=2048,TARGET_QUERY=6,
        fitted_model=fitted_model,previous_model=previous_model,
        covariance_calibration=covariance_calibration,clock_estimate=clock_estimate,
        law=law,draw_records=pr.draw_records)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(STRESS_SOURCE),'exec'),mod.__dict__)
    return mod


h=load_helpers()


def traced_encoder():
    tree=ast.parse(pr.C1_SOURCE.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='generalized_encode')
    source=ast.get_source_segment(pr.C1_SOURCE.read_text(encoding='utf-8'),node)
    source=source.replace('def generalized_encode(', 'def generalized_encode_trace(',1)
    anchor='h_all=np.zeros((C,T,G,5));h_honest=h_all.copy();saturation=np.zeros((C,T,G));active_count=saturation.copy()'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'\n    worker_z=np.empty((C,T,N),dtype=np.int16)')
    anchor='counts[c,t,g]=np.bincount(z,minlength=D)'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+';worker_z[c,t,ix]=z')
    anchor='saturated_events=saturation,active_events=active_count,branch_residual=np.array(residual))'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+',dict(z=worker_z,g=groups)')
    env=dict(np=np,GRID=GRID,IP=IP,QU=QU,CUTS=CUTS,ATOMS=ATOMS)
    exec(compile(source,'read_only_c1_with_worker_trace','exec'),env)
    return env['generalized_encode_trace']


TRACE_ENCODE=traced_encoder()


def residual_encode(records,mu,d,R,world,coins):
    p,offline,worker=TRACE_ENCODE(records,mu,d,R,world,coins,'comp','residual')
    golden,gold_offline=pr.GENERALIZED_ENCODE(records,mu,d,R,world,coins,'comp','residual')
    assert all(np.array_equal(p[k],golden[k]) for k in p)
    assert np.array_equal(offline['assignment'],gold_offline['assignment'])
    assert p['counts'].shape[-2:]==(2,10) and np.array_equal(p['views'],[0,1])
    assert np.array_equal(p['ng'],[world['N']//2,world['N']-world['N']//2])
    assert np.all(p['counts'].sum(-1)==p['ng'][None,None,:])
    for c in range(p['counts'].shape[0]):
        for t in range(p['counts'].shape[1]):
            for g in range(2):
                zz=worker['z'][c,t,worker['g'][c,t]==g]
                assert np.array_equal(np.bincount(zz,minlength=10),p['counts'][c,t,g])
    return p,offline,worker


def primary_maps():
    old=pr.packet_index();new={}
    for path in sorted((PROJECT/'outputs/residual_primary_20261013/results').glob('main_*/packet_*.npz')):
        label=path.stem.removeprefix('packet_');assert label not in new;new[label]=path
    assert set(new)==set(old)
    return old,new


def sources():
    files=[Path(__file__),PRIMARY_RUNNER,STRESS_SOURCE,pr.C1_SOURCE,
           pr.ROUND/'frozen_model.json',pr.ROUND/'test_split_lock.json']
    files+=list(pr.ROUND.glob('*.py'))+list(pr.UPGRADE.glob('*.py'))
    return {str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(files))}


def jobs(scene):
    result=[]
    for seed in SEEDS:
        for block in BLOCKS:
            for eps in [.5,1.,2.,4.]:result.append(dict(family='budget',scene=scene,seed=seed,block=block,eps=eps,rho=.6))
            for eps in EPS:
                for rho in [.1,.3,.6,.9]:result.append(dict(family='participation',scene=scene,seed=seed,block=block,eps=eps,rho=rho))
                for setting in STRESSES:result.append(dict(family='stress',scene=scene,seed=seed,block=block,eps=eps,setting=setting['name']))
                for kind in ATTACKS:result.append(dict(family='attack',scene=scene,seed=seed,block=block,eps=eps,kind=kind,cap=.05))
                for kind in ['positive','influence-high']:
                    for cap in [0.,.025,.1]:result.append(dict(family='cap',scene=scene,seed=seed,block=block,eps=eps,kind=kind,cap=cap))
    for seed in SEEDS:
        for block in CBLOCKS:
            for world in CWORLDS:
                for T in PREFIXES:result.append(dict(family='causal',scene=scene,seed=seed,block=block,world=world,T=T))
    order={'budget':0,'participation':1,'stress':2,'attack':3,'cap':4,'causal':5}
    return sorted(result,key=lambda j:(order[j['family']],j['seed'],j['block'],j.get('eps',0),j.get('kind',''),j.get('T',0)))


def label(job):
    return '_'.join(f'{k}-{str(v).replace(".","p")}' for k,v in sorted(job.items()))


def get_primary(scene,seed,block,world,old,new):
    key=f'{scene}_{seed}_{block}_{world}'
    p=load_npz(old[key]);r=load_npz(new[key]);pred=load_npz(new[key].with_name(new[key].name.replace('packet_','predictions_')))
    assert np.array_equal(p['truth'],r['truth']) and np.array_equal(p['mu'],r['mu'])
    assert int(p['start'])==pr.SPLIT[scene]['starts'][block]
    assert int(p['codec_seed'])==seed+block*41+world*301
    assert int(r['record_seed'])==seed+block*23+world*101
    return p,r,pred['our_residual_primary']


def fit(scene,p,context,world,seed,T=8,steps=160):
    assert 'truth' not in p
    started=time.perf_counter()
    f,diag=fitted_model(scene,p['counts'],context['mu'],p['rad'],p['centers'],p['ng'],
        context['pvar'],world['eps'],list(p['views']),context['errors'],pr.MODEL,
        world.get('server_cap',world.get('alpha',0.)),seed,symbols=10,steps=steps)
    return f,diag,time.perf_counter()-started


def pure_inputs(r):return {k:r[k] for k in ['counts','rad','centers','ng','views']}


def compute(job,old,new,d,assets,steps=160):
    scene=job['scene'];seed=job['seed'];block=job['block'];fam=job['family']
    reuse=False;attack_diag={};input_source='';record_seed=None;coins=None
    if fam=='causal':
        wi=job['world'];world=dict(pr.WORLDS[wi]);T=job['T']
        p,r,cached=get_primary(scene,seed,block,wi,old,new);truth=p['truth'][:,:T].copy()
        context={'mu':p['mu'][:,:T].copy(),'errors':p['errors'][:,:,:T].copy(),
                 'pvar':p['pvar'][:,:T].copy() if p['pvar'].ndim>1 else p['pvar'].copy()}
        pure={k:(r[k][:,:T].copy() if k in ['counts','rad','centers'] else r[k].copy()) for k in ['counts','rad','centers','ng','views']}
        if T==8:prediction=cached;diag={'exact_new_primary_cache':True};seconds=0.;reuse=True
        else:prediction,diag,seconds=fit(scene,pure,context,world,seed,T,steps)
        input_source=f'new-primary-{scene}_{seed}_{block}_{wi}';start=int(p['start'])
        record_seed=seed+block*23+wi*101;coins=int(p['codec_seed'])
    elif fam=='budget' and job['eps'] in [.5,2.]:
        eps=job['eps'];wi=[.5,2.].index(eps);world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive');T=8
        found=list((PROJECT/'work/next_round/results').glob(f'budget_test_{scene}_*/packet_{scene}_{seed}_{block}_{eps:g}.npz'))
        assert len(found)==1
        p=load_npz(found[0]);truth=p['truth'];mu=p['mu'];start=int(p['start']);coins=int(p['codec_seed'])
        record_seed=seed+block*23+wi*101+7001
        assert int(p['acquisition_seed'])==record_seed and coins==seed+block*41+wi*301+7001
        records=pr.draw_records(truth,mu,d,world,record_seed)
        mixed=pr.encode(records,mu,d,p['R'],world,coins,True)
        assert all(np.array_equal(p[k],v) for k,v in zip(['counts','rad','centers','ng','views'],mixed[:5]))
        pure,offline,worker=residual_encode(records,mu,d,p['R'],world,coins)
        context={k:p[k] for k in ['mu','errors','pvar']};prediction,diag,seconds=fit(scene,pure,context,world,seed,steps=steps)
        input_source=str(found[0].relative_to(PROJECT))
    else:
        eps=job['eps'];wi=0 if eps==4 else 3
        p,r,cached=get_primary(scene,seed,block,wi,old,new);truth=p['truth'];mu=p['mu'].copy();T=8;start=int(p['start'])
        coins=int(p['codec_seed']);record_seed=seed+block*23+wi*101
        world=dict(N=2048,eps=eps,rho=job.get('rho',.6),alpha=0.,attack='positive')
        context={k:p[k] for k in ['mu','errors','pvar']};input_source=f'primary-{scene}_{seed}_{block}_{wi}'
        if fam=='budget' or (fam=='participation' and job['rho']==.6):
            pure=pure_inputs(r);prediction=cached;diag={'exact_new_primary_cache':True};seconds=0.;reuse=True
        elif fam=='participation':
            code=[.1,.3,.6,.9].index(job['rho'])+10
            record_seed+=code*100003;coins=seed+block*41+wi*301+code*100019
            records=pr.draw_records(truth,mu,d,world,record_seed)
            pure,offline,worker=residual_encode(records,mu,d,p['R'],world,coins)
            prediction,diag,seconds=fit(scene,pure,context,world,seed,steps=steps)
        else:
            setting=next(s for s in STRESSES if s['name']==job['setting']) if fam=='stress' else {}
            if setting.get('context')=='shift':mu=np.clip(mu+1.,d['lo'][:,None,None],d['hi'][:,None,None])
            elif setting.get('context')=='no-history':
                if seed not in assets:assets[seed]=public_assets(scene,seed,d)
                net=assets[seed][0]
                mu=h.no_history_forecast(net,d['cal'],d['dt'],d['lo'],d['hi'],start,8,truth.shape[0])
            actual=.05 if fam in ['attack','cap'] else 0.
            fixed=h.bad_ids(len(mu),actual,h.stable_seed(scene,seed,block,'bad-identity-before-draw'))
            records=h.generate(truth,mu,d,setting,record_seed,fixed)
            pure,offline,worker=residual_encode(records,mu,d,p['R'],world,coins)
            context={'mu':mu,'pvar':p['pvar'],'errors':p['errors']}
            if fam in ['attack','cap']:
                assert all(np.array_equal(pure[k],r[k]) for k in ['counts','rad','centers','ng','views']),'Clean pure report cache mismatch.'
                ctx=h.PublicContext(scene,mu,pure['rad'],pure['centers'],pure['ng'],list(pure['views']),p['pvar'],p['errors'],eps,d['lo'],d['hi'],query_times(d,start),pr.MODEL)
                own=h.own_reports(worker,fixed)
                sensors=h.own_active_sensors(records,fixed) if job['kind'].startswith('own-sensor-') else None
                historical_label=f'{scene}_{seed}_{block}_e{eps:g}_{job["kind"]}-0.05'
                after,attack_diag=h.attack(pure['counts'],ctx,own,job['kind'],h.stable_seed(historical_label,'payload'),cached,sensors)
                pure['counts']=after;world['server_cap']=job['cap']
                assert not attack_diag['honest_raw_access'] and not attack_diag['reference_truth_access']
                # Cap changes only the server correction, not the attacker payload.
                # All cap levels reuse the alpha=.05 payload, with fixed static IDs.
            prediction,diag,seconds=fit(scene,pure,context,world,seed,steps=steps)
    prediction=np.clip(prediction,d['lo'][:,None,None],d['hi'][:,None,None])
    assert prediction.shape==truth.shape and np.isfinite(prediction).all()
    error=prediction-truth
    setting=job.get('setting',job.get('kind',''))
    if fam in ['attack','cap']:setting=f'{job["kind"]}-0.05'
    row=dict(family=fam,scene=scene,seed=seed,block=block,world=job.get('world',-1),T=T,
        eps=world['eps'],N=world['N'],rho=world['rho'],setting=setting,
        server_cap=job.get('cap',0.),alpha_actual_nominal=.05 if fam in ['attack','cap'] else 0.,method='our',
        rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
        physical_rmse=float(np.sqrt(np.mean((error*d['std'][:,None,None])**2))),
        latest_window_rmse=float(np.sqrt(np.mean(error[:,-1]**2))),
        target_query_rmse=float(np.sqrt(np.mean(error[:,:,6]**2))),seconds=seconds,
        start=start,record_seed=record_seed,codec_seed=coins,cache_reused=reuse,optimizer_steps=steps,
        targets=error.size,additional_private_release=0 if fam=='causal' or reuse else 1,
        input_source=input_source,estimator_excludes_truth=True,full_population_retained=True)
    return row,pure,context,truth,prediction,diag,attack_diag


def run(scene,chunk,chunks,families=None,pilot=False):
    old,new=primary_maps();d=pr.scene_data(scene);guards=sources();assets={}
    work=jobs(scene)
    if families:work=[j for j in work if j['family'] in families]
    work=work[chunk::chunks]
    if pilot:
        work=[next(j for j in work if j['family']==f) for f in ['budget','participation','stress','attack','cap','causal']]
        work[0]=dict(family='budget',scene=scene,seed=101,block=2,eps=.5,rho=.6)
        work[1]=dict(family='participation',scene=scene,seed=101,block=2,eps=1.,rho=.1)
        work[3]=dict(family='attack',scene=scene,seed=101,block=2,eps=1.,kind='influence-high',cap=.05)
        work[4]=dict(family='cap',scene=scene,seed=101,block=2,eps=1.,kind='positive',cap=0.)
        work[5]=dict(family='causal',scene=scene,seed=101,block=0,world=3,T=1)
    out=OUTPUT/('pilot' if pilot else f'results/{scene}_{chunk}')
    out.mkdir(parents=True,exist_ok=True);rows=[];began=time.perf_counter()
    if (out/'lock.json').exists() and not pilot:
        locked=json.loads((out/'lock.json').read_text(encoding='utf-8'))
        assert locked['source_hashes']==guards and locked['jobs']==work,'Changed source or queue on resume.'
    write_json(out/'lock.json',dict(scene=scene,chunk=chunk,chunks=chunks,jobs=work,source_hashes=guards,
        method='two equal residual D10 cohorts; only Ours rerun',baseline_execution=False,public_training=False))
    for job in work:
        case=label(job);metricpath=out/f'metric_{case}.csv'
        if metricpath.exists():
            with metricpath.open(newline='',encoding='utf-8') as f:row=next(csv.DictReader(f))
            rows.append(row);continue
        row,pure,context,truth,prediction,diag,attack_diag=compute(job,old,new,d,assets)
        np.savez_compressed(out/f'prediction_{case}.npz',truth=truth,our=prediction,mu=context['mu'])
        np.savez_compressed(out/f'packet_{case}.npz',**pure,mu=context['mu'],errors=context['errors'],pvar=context['pvar'])
        write_json(out/f'diagnostic_{case}.json',dict(metric=row,fit=diag,attack=attack_diag,
            report_trace_matches_c1=True,estimator_excludes_truth=True,baseline_execution=False))
        write_rows(metricpath,[row]);rows.append(row);write_rows(out/'metrics.csv',rows)
        print('PURE-SUPPLEMENT',scene,chunk,row['family'],case,f'rmse={row["rmse"]:.6f}',f'fit={row["seconds"]:.2f}s',flush=True)
    current={r:sha(PROJECT/r) for r in guards};assert current==guards
    write_rows(out/'metrics.csv',rows)
    write_json(out/'completion.json',dict(complete=True,expected_cases=len(work),completed_cases=len(rows),
        source_unchanged=True,public_training=False,baseline_execution=False,wall_seconds=time.perf_counter()-began))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',choices=pr.SCENES,required=True)
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1)
    ap.add_argument('--families',default='');ap.add_argument('--pilot',action='store_true');ap.add_argument('--run',action='store_true')
    a=ap.parse_args();assert 0<=a.chunk<a.chunks
    if a.run or a.pilot:run(a.scene,a.chunk,a.chunks,a.families.split(',') if a.families else None,a.pilot)
    else:
        work=jobs(a.scene);print(json.dumps(dict(scene=a.scene,total_rows=len(work),
            family_rows={f:sum(j['family']==f for j in work) for f in ['budget','participation','stress','attack','cap','causal']},
            new_fits=580,primary_cache_rows=80,baseline_execution=False,public_training=False),indent=2))


if __name__=='__main__':main()
