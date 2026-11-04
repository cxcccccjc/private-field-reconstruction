"""Retrospective calibration separation; manuscript and primary evidence read-only.

Every candidate uses the retained completed solver. Candidate selection uses
preceding public blocks only. Later public blocks fit a new mixture weight.
No target result is used to select a policy or to replace the paper's method.
"""
from pathlib import Path
import argparse, concurrent.futures, copy, hashlib, json, os, sys, time, traceback
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.path.insert(0,str(ROOT/'work/solver_completion_20261015'))
import runtime as rt
import solver as sv
np,pd=rt.np,rt.pd
rt.torch.set_num_threads(1)
OUT=ROOT/'outputs/c2_calibration_separation_20261016'
PAPER=ROOT/'outputs/current_manuscript'
C3=ROOT/'outputs/c3_matched_controls_20261016'
SCENES=['metro','beijing','occupancy']
CONDS=['Base','N512','N4096','epsilon1','rho0.2','alpha0.05']
FAMILIES=rt.PARTNERS
METRICS=['rmse','mae','mse','shape_rmse','increment_rmse','p95','maximum']
NUMERICAL_RECOVERIES=[]
_trend_solve=rt.r.t.solve_window

def certified_trend_window(a,B,f,tau,initial=None):
    """Complete a failed convex solve using its affine limit, if certified.

    At sufficiently large tau the affine solution is also the full trend
    optimum. Accept it only when the unchanged full-objective LP gap meets
    the original 2e-7 tolerance. Do not weaken that tolerance or omit a grid
    candidate. The retained selected configurations are otherwise untouched.
    """
    try:return _trend_solve(a,B,f,tau,initial)
    except AssertionError as exc:
        if tau is None:raise
        x,diag=_trend_solve(a,B,f,None,initial)
        gap,_=rt.r.t.certificate(a,B,f,x,tau)
        if gap>2e-7:raise exc
        diag=dict(diag,gap=float(gap),objective=float(rt.r.t.loss_grad(a,B,f,x)[0]+tau*np.abs(rt.r.t.D2@x).sum()),certified_affine_completion=True)
        NUMERICAL_RECOVERIES.append(dict(tau=tau,gap=float(gap),initial_error=repr(exc)))
        return x,diag

rt.r.t.solve_window=certified_trend_window

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def save(p,v):
    p=Path(p);assert p.resolve().is_relative_to(OUT.resolve())
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=rt.p.json_default),encoding='utf8')
    os.replace(tmp,p)
def uid(name,cfg):return name+'::'+cfg['id']

def grid(sc):
    result=[]
    def add(name,cfg):result.append(dict(key=uid(name,cfg),family=name,config=copy.deepcopy(cfg)))
    for name in ['GLS','Scalar-D10']:
        for cfg in rt.c.candidates(sc,name):add(name,cfg)
    for cfg in rt.r.t.CANDIDATES:add(rt.r.t.METHOD,cfg)
    for cfg in rt.u.CANDIDATES:add('previous_'+cfg['loss'].upper(),cfg)
    for cfg in rt.q.CANDIDATES:
        add('candidate',cfg)
        add('candidate_NLL',dict(cfg,loss='nll',id=cfg['id']+'_nll'))
    assert len({x['key'] for x in result})==len(result)
    return result

def protocols():
    p={}
    for n in [2,4,6,8]:
        p[f'shared_{n}']=dict(selection=list(range(n)),weight=list(range(n)),held=list(range(n,8)),kind='full-reselection',target=True)
    for n in [2,4,6]:
        p[f'split_{n}_{8-n}']=dict(selection=list(range(n)),weight=list(range(n,8)),held=[],kind='full-reselection',target=True)
    p['split_4_2_hold2']=dict(selection=list(range(4)),weight=[4,5],held=[6,7],kind='full-reselection',target=True)
    for b in range(8):
        ids=[i for i in range(8) if i!=b]
        p[f'leaveout_{b}']=dict(selection=ids,weight=ids,held=[b],kind='full-reselection',target=False)
    for n in [2,4,6,8]:
        for side in ['first','last'] if n<8 else ['all']:
            ids=list(range(n)) if side=='first' else list(range(8-n,8))
            p[f'fixed_{side}_{n}']=dict(selection=[],weight=ids,held=[i for i in range(8) if i not in ids],kind='fixed-family',target=True)
    for b in range(8):
        ids=[i for i in range(8) if i!=b]
        p[f'fixed_leaveout_{b}']=dict(selection=[],weight=ids,held=[b],kind='fixed-family',target=True)
    return p

def register():
    dst=OUT/'contract.json'
    assert not dst.exists()
    pub=pd.read_csv(PAPER/'reproduction/public_case_manifest.csv')
    target=pd.read_csv(PAPER/'reproduction/primary_case_manifest.csv')
    assert len(pub)==96 and len(target)==1800
    for sc in SCENES:
        assert pub[pub.scene==sc].start.max()+8<=target[target.scene==sc].start.min()
    protected={str(p.relative_to(ROOT)):sha(p) for p in PAPER.rglob('*') if p.is_file() and p.suffix in {'.tex','.pdf','.bib','.cls'}}
    for p in [ROOT/'outputs/mainline_decision_20261016/TABLE_II_updated.csv',C3/'cell_means.csv',C3/'paired_cells.csv']:
        protected[str(p.relative_to(ROOT))]=sha(p)
    value=dict(frozen_utc=stamp(),question='How sensitive are calibration and reconstruction to public data amount and to separating configuration selection from weight fitting?',
        scope='Retrospective within existing development environments. Upstream predictor, Base, report channel, radius/error calibration, and model-design choices remain frozen. Does not create an untouched environment or eliminate earlier design exposure.',
        manuscript='No manuscript, appendix, main table, or original figure is modified. No diagnostic policy is promoted using target results.',
        primary='split_4_4: configurations and family chosen on the first four public blocks; final weight fitted on the last four. Evaluate unchanged 1800 primary cases.',
        secondary='split_2_6, split_6_2 and 4/2/2 public selection/weight/holdout. Shared-n and fixed-family early/late-n diagnose data amount and temporal shift; leave-one-block-out diagnoses selection stability.',
        protocols=protocols(),grids={sc:grid(sc) for sc in SCENES},public_cases=rt.public_cases('original'),target_cases=rt.target_cases('original'),
        config_selection='Within GLS, Scalar-D10, L1 trend, previous_GLS, previous_NLL and candidate(GLS), minimize mean public episode NRMSE on the selection subset, ties by configuration id. candidate_NLL uses the exact same configuration as the selected candidate GLS, with loss switched to NLL, preserving the original coupled selection rule. Its full grid is cached for split-specific configurations, not independently cherry-picked.',
        family_selection='Fit a provisional ridge mixture weight on the selection subset for each of the seven selected candidates; choose minimum penalized public node MSE, ties by family name. Freeze family/configuration; re-estimate only the final weight on the declared weight subset.',
        weight_formula='w=clip(-mean((Base-y)*(Aux-Base))/(mean((Aux-Base)^2)+0.05*mean((Base-y)^2)),0,1). No extra target-dependent rule.',
        numerical_policy='All new predictions use solver_completion_20261015/solver.py, accepted nullspace strength .25, physical bounds only, no automatic envelope/persistence replacement. Exact matching final-solver caches may be reused. Historical boxed-grid predictions are not used as final predictions or current selection scores.',
        controls='Retain current our, GLS, Scalar-D10 and all C3 public controls. Additionally retain GLS/Scalar selected on the corresponding selection subset, with equal total available public data. Original 13 literature configurations remain unchanged.',
        statistics=dict(unit='Average five report executions within each target episode; 20 paired chronological blocks per scene, six conditions jointly resampled. No random repetitions treated as new sources.',draws=20000,block_length=4,sensitivity_lengths=[1,2,8],seed=2026101607,primary_family='split_4_4 vs current our, Base, GLS and Scalar-D10 across 18 cells; report joint max-standardized bootstrap bands and pointwise intervals.',thresholds='2% relative deterioration and 5% adverse-block rate are diagnostic summaries, not validated deployment tolerances or acceptance tests.'),
        upstream_scope='Full-grid reselection covers decoder configuration/family and the final scalar weight, conditional on frozen upstream models, public preprocessing and development choices. First-stage provisional weights are selection scores; later final weights use disjoint public blocks.',
        protected=protected,endpoint_policy=read(PAPER/'reproduction/endpoint_policies.json'),solver_sha={str(Path(p).relative_to(ROOT)):sha(p) for p in [sv.__file__,rt.__file__,rt.core.__file__]})
    save(dst,value)
    print('REGISTERED', {sc:len(grid(sc)) for sc in SCENES},len(protocols()),'protocols',flush=True)

def assert_frozen():
    ct=read(OUT/'contract.json')
    assert all(sha(ROOT/p)==h for p,h in ct['solver_sha'].items())
    return ct

def public_job(ca):
    tag=rt.r.label(ca);dest=OUT/f'public/{tag}.npz'
    if dest.exists() and dest.with_suffix('.json').exists():return dict(case=tag,status='cached')
    sc,seed,block,ep=ca;pk,base,y=rt.get_public('original',ca);pk=rt.clean_input(pk)
    old=rt.packet(rt.OUT/f'original/public/{tag}.npz');oldbank=rt.bank('original',sc,ep)
    assert np.array_equal(y,old['truth']) and np.array_equal(base,old['Base'])
    arr={'truth':y,'Base':base};rows=[];start=time.perf_counter();reuse=0;recovery_start=len(NUMERICAL_RECOVERIES)
    for row in grid(sc):
        name,cfg,key=row['family'],row['config'],row['key'];origin='new completed solver'
        if name=='GLS':pred=old['GLS:'+cfg['id']];origin='completed GLS grid cache'
        elif name=='Scalar-D10':pred=old['Scalar:'+cfg['id']];origin='completed scalar grid cache'
        elif cfg==oldbank[name]:pred=old[name];origin='exact completed configuration cache'
        else:pred,diag=sv.fit(sc,pk,ep,name,cfg)
        assert pred.shape==y.shape and np.isfinite(pred).all()
        assert np.all(pred>=pk['lo'][:,None,None]) and np.all(pred<=pk['hi'][:,None,None])
        if origin!='new completed solver':reuse+=1
        arr[key]=pred;rows.append(dict(key=key,origin=origin,**rt.metrics(pred,y)))
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**arr)
    result=dict(case=ca,seconds=time.perf_counter()-start,reused=reuse,new=len(rows)-reuse,candidates=rows,numerical_recoveries=NUMERICAL_RECOVERIES[recovery_start:])
    save(dest.with_suffix('.json'),result)
    return dict(case=tag,status='complete',seconds=result['seconds'],new=result['new'])

def run_public(workers):
    ct=assert_frozen();jobs=ct['public_cases'];begin=time.perf_counter();errors=[];done=0
    print('PUBLIC GRID START',len(jobs),'cases',workers,'workers',flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(public_job,ca):ca for ca in jobs}
        for fu in concurrent.futures.as_completed(futures):
            try:
                ans=fu.result();done+=1
                print('PUBLIC',done,'/',len(jobs),ans,'elapsed',round(time.perf_counter()-begin),flush=True)
            except Exception as ex:
                errors.append(dict(case=futures[fu],error=repr(ex),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
    save(OUT/'public_completion.json',dict(completed=done,expected=len(jobs),errors=errors,seconds=time.perf_counter()-begin))
    assert not errors

def choose_config(values,grid_,ids,family):
    allowed=[z for z in grid_ if z['family']==family]
    return min(allowed,key=lambda z:(float(np.mean([rt.metrics(v[z['key']],v['truth'])['rmse'] for v in values if v['_block'] in ids])),z['config']['id']))

def weight(values,key,ids):
    vv=[v for v in values if v['_block'] in ids]
    return rt.choose_weight([v['Base'] for v in vv],[v[key] for v in vv],[v['truth'] for v in vv])

def evaluate_public(values,key,w,ids):
    vv=[v for v in values if v['_block'] in ids]
    if not vv:return None
    out={}
    for label in ['mixture','Base','Auxiliary']:
        mets=[rt.metrics(v['Base']+w*(v[key]-v['Base']) if label=='mixture' else v['Base'] if label=='Base' else v[key],v['truth']) for v in vv]
        out[label]={k:float(np.mean([m[k] for m in mets])) for k in METRICS}
    return out

def select():
    ct=assert_frozen();dst=OUT/'policies.json';assert not dst.exists()
    assert not (OUT/'target').exists()
    result={};rows=[];ranking=[]
    for sc in SCENES:
        result[sc]={};grid_=ct['grids'][sc]
        for ep in [1.,4.]:
            vv=[]
            for ca in ct['public_cases']:
                if ca[0]==sc and ca[-1]==ep:
                    v=rt.packet(OUT/f'public/{rt.r.label(ca)}.npz');v['_block']=ca[2];vv.append(v)
            assert len(vv)==16
            result[sc][str(ep)]={}
            for label,pr in ct['protocols'].items():
                if pr['kind']=='fixed-family':
                    old=ct['endpoint_policy'][sc][str(ep)]['primary'];key=uid(old['partner'],old['config'])
                    chosen=dict(key=key,family=old['partner'],config=old['config']);family_scores=[];provisional=None;controls={}
                else:
                    sels={name:choose_config(vv,grid_,pr['selection'],name) for name in FAMILIES if name!='candidate_NLL'}
                    nll_cfg=dict(sels['candidate']['config'],loss='nll',id=sels['candidate']['config']['id']+'_nll')
                    sels['candidate_NLL']=dict(key=uid('candidate_NLL',nll_cfg),family='candidate_NLL',config=nll_cfg)
                    family_scores=[dict(z,**weight(vv,z['key'],pr['selection'])) for z in sels.values()]
                    family_scores.sort(key=lambda z:(z['public_objective'],z['family']))
                    chosen={k:family_scores[0][k] for k in ['key','family','config']};provisional=family_scores[0]['weight']
                    scalar_controls=[dict(z,key='Scalar-control::'+z['config']['id']) for z in grid_ if z['family']=='Scalar-D10']
                    controls={'GLS':sels['GLS'],'Scalar-D10':choose_config(vv,scalar_controls,pr['selection'],'Scalar-D10')}
                    for z in family_scores:ranking.append(dict(scene=sc,epsilon=ep,protocol=label,**z))
                w=weight(vv,chosen['key'],pr['weight'])
                if label=='fixed_all_8':
                    assert abs(w['weight']-ct['endpoint_policy'][sc][str(ep)]['primary']['weight'])<1e-12
                rec=dict(chosen,**w,provisional_weight=provisional,controls=controls,selection_blocks=pr['selection'],weight_blocks=pr['weight'],held_blocks=pr['held'],family_scores=family_scores,
                    held_public=evaluate_public(vv,chosen['key'],w['weight'],pr['held']))
                result[sc][str(ep)][label]=rec
                rows.append(dict(scene=sc,epsilon=ep,protocol=label,family=rec['family'],config=rec['config']['id'],weight=rec['weight'],provisional_weight=provisional,selection_blocks=len(pr['selection']),weight_blocks=len(pr['weight']),held_blocks=len(pr['held']),
                    held_nrmse=rec['held_public']['mixture']['rmse'] if rec['held_public'] else None,held_base_nrmse=rec['held_public']['Base']['rmse'] if rec['held_public'] else None))
    save(dst,dict(frozen_utc=stamp(),policies=result,contract_sha=sha(OUT/'contract.json'),no_target_access=True))
    pd.DataFrame(rows).to_csv(OUT/'policy_stability.csv',index=False)
    pd.DataFrame(ranking).to_csv(OUT/'family_ranking.csv',index=False)
    print('POLICIES FROZEN BEFORE TARGET INFERENCE',len(rows),'scene-budget-protocol cells',flush=True)

def target_job(ca):
    tag=rt.r.label(ca);dest=OUT/f'target/{tag}.npz'
    if dest.exists() and dest.with_suffix('.json').exists():return dict(case=tag,status='cached')
    ct=read(OUT/'contract.json');pol=read(OUT/'policies.json')['policies'];sc,seed,block,wi=ca
    pk,base,y,refs,ep=rt.get_target('original',ca);pk=rt.clean_input(pk)
    src=rt.packet(rt.OUT/f'original/target/{tag}.npz');c3=rt.packet(C3/f'predictions/{tag}.npz')
    assert np.array_equal(y,src['truth']) and np.array_equal(y,c3['truth'])
    arr={'truth':y,'Base':base,**{name:c3[name] for name in ['our','GLS','Scalar-D10','Public forecast','Public bias','Persistence']}}
    endpoint=ct['endpoint_policy'][sc][str(ep)];cache={uid(endpoint['primary']['partner'],endpoint['primary']['config']):src['our-completed-auxiliary'],uid('GLS',endpoint['GLS']['config']):src['GLS'],'Scalar-control::'+endpoint['Scalar-D10']['config']['id']:src['Scalar-D10']}
    secs=time.perf_counter();new=0
    def get(key,name,cfg):
        nonlocal new
        if key not in cache:
            if key.startswith('Scalar-control::'):
                pred,diag=rt.c.scalar(pk,ep,cfg,'Scalar-D10');cache[key]=rt.bounded(pred,pk)
            else:cache[key],diag=sv.fit(sc,pk,ep,name,cfg)
            new+=1
        return cache[key]
    for label,pr in ct['protocols'].items():
        if not pr['target']:continue
        pp=pol[sc][str(ep)][label];aux=get(pp['key'],pp['family'],pp['config'])
        arr[label]=rt.mix(base,aux,pp['weight'],pk)
        if label in ['split_4_4','split_4_2_hold2','shared_8']:
            for name,cc in pp['controls'].items():arr[label+' / '+name]=get(cc['key'],cc['family'],cc['config'])
    rows=[]
    for name,pred in arr.items():
        if name=='truth':continue
        assert pred.shape==y.shape and np.isfinite(pred).all()
        assert np.all(pred>=pk['lo'][:,None,None]) and np.all(pred<=pk['hi'][:,None,None])
        rows.append(dict(method=name,**rt.metrics(pred,y)))
    # The all-eight fixed-family estimate must recover the paper exactly.
    assert np.max(abs(arr['fixed_all_8']-arr['our']))<1e-12
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**arr)
    save(dest.with_suffix('.json'),dict(case=ca,epsilon=ep,condition=CONDS[wi],metrics=rows,new_solver_fits=new,seconds=time.perf_counter()-secs,policy_sha=sha(OUT/'policies.json')))
    return dict(case=tag,status='complete',new=new)

def run_target(workers):
    ct=assert_frozen();assert (OUT/'policies.json').exists();begin=time.perf_counter();done=0;errors=[]
    print('TARGET START',len(ct['target_cases']),'cases',workers,'workers',flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(target_job,ca):ca for ca in ct['target_cases']}
        for fu in concurrent.futures.as_completed(futures):
            try:ans=fu.result();done+=1
            except Exception as ex:errors.append(dict(case=futures[fu],error=repr(ex),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
            if done%50==0:print('TARGET',done,'/',len(ct['target_cases']),'elapsed',round(time.perf_counter()-begin),flush=True)
    save(OUT/'target_completion.json',dict(completed=done,expected=len(ct['target_cases']),errors=errors,seconds=time.perf_counter()-begin))
    assert not errors

def worker(mode,chunk,chunks):
    ct=assert_frozen();jobs=ct['public_cases' if mode=='public' else 'target_cases'][chunk::chunks]
    fun=public_job if mode=='public' else target_job
    begin=time.perf_counter();errors=[];done=0
    for ca in jobs:
        try:
            ans=fun(ca);done+=1
            print(mode,chunk,done,'/',len(jobs),ans,'seconds',round(time.perf_counter()-begin),flush=True)
        except Exception as ex:
            errors.append(dict(case=ca,error=repr(ex),trace=traceback.format_exc()))
            print('ERROR',errors[-1],flush=True)
    save(OUT/f'{mode}_worker_{chunk}.json',dict(completed=done,expected=len(jobs),errors=errors,seconds=time.perf_counter()-begin))
    assert not errors

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','public','select','target','worker-public','worker-target']);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=8);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='public':run_public(a.workers)
    elif a.mode=='select':select()
    elif a.mode.startswith('worker-'):worker(a.mode.removeprefix('worker-'),a.chunk,a.chunks)
    else:run_target(a.workers)
