"""Public-only refitting followed by a frozen, matched-report regression."""
from runtime import *
import argparse, concurrent.futures, traceback
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)
PHASES=['original','external','fresh']

def code_hashes():
    return {str(x.relative_to(ROOT)):sha(x) for x in [Path(__file__),Path(__file__).with_name('runtime.py'),Path(__file__).with_name('solver.py'),Path(core.__file__)]}

def register():
    dst=OUT/'contract.json'
    if dst.exists():
        assert read(dst)['code_hashes']==code_hashes();return
    paper_files=[x for x in PAPER.rglob('*') if x.is_file() and x.suffix in ['.tex','.pdf','.bib','.sty','.cls'] and 'ccfa-review-reports' not in x.parts]
    cases={ph:dict(public=public_cases(ph),target=target_cases(ph)) for ph in PHASES}
    value=dict(created_utc=stamp(),code_hashes=code_hashes(),paper_hashes={str(x.relative_to(ROOT)):sha(x) for x in paper_files},cases=cases,
        primary='our-completed: preserve previously chosen auxiliary family. If GLS, reselect its original public grid after solver completion. Otherwise preserve its configuration. Refit the original ridge weight on the same preceding public cases.',
        secondary='our-reselected: exploratory full reselection of the same seven-family bank. GLS uses the independently reselected grid configuration; other families use frozen configurations with the accepted nullspace repair. Select partner by public penalized mixture MSE. Report all outcomes, not target-driven choice.',
        numerical_change='Inherited GLS: original Adam solution plus feasible public and zero starts, L-BFGS-B, preserve all finite starts, choose lowest exact fitting objective. Same coordinate domain and postclip convention, no global certificate.',
        controls=['GLS','Scalar-D10','Base','our-002','our-anchor','TIME-DMF','TTDI','PCKV-GRR+public-prior'],
        original_literature='Reuse all frozen original main-table literature rows including context-enhanced forms; manuscript table unchanged.',
        scope='2744 previously exposed inputs. Development/regression, not independent confirmation.',
        preserved='No private re-encoding, changes to neural forecast, time partition, report alphabet, or privacy unit. No D4 or fixed-half-weight comparison.',
        pvar='GLS uses original stored public pvar when available (as independently selected historical GLS), fallback mean(errors^2). Inherited non-GLS families use the unchanged accepted anchor implementation. Scalar control uses its independent stored pvar and original public grid.',
        selection='GLS and Scalar minimize equal-case public NRMSE, ties by config id. Mixture weight w=clip(-mean(e*d)/(mean(d^2)+0.05*mean(e^2)),0,1). No target truth in estimation API.',
        thresholds=dict(primary_mean_relative_regression_tolerance=.02,original_cell_relative_regression_tolerance=.05,normalized_stationarity_tolerance=1e-6,finite_output_required=True,physical_bounds_required=True),
        thresholds_note='Practical preservation screen fixed before new aggregate target evaluation; not a guarantee and not a new statistical noninferiority margin on unseen data.',
        primary_metric='episode NRMSE; average predictor/report repetitions within temporal block. Group by source and condition. Safety: physical RMSE, pooled MSE, maximum and top-10% block error. Repetitions are not independent environments.',
        diagnostic_exposure='Known SML failure and one chronological public case per original scene used for unit validation only.',
        method_promotions='Do not promote exploratory family reselection by target scores; a failure of primary triggers a documented mechanism decision and new confirmation.')
    save(dst,value);print('REGISTERED',sum(len(v['public']) for v in cases.values()),sum(len(v['target']) for v in cases.values()),flush=True)

def assert_frozen():
    assert read(OUT/'contract.json')['code_hashes']==code_hashes()

def public_job(job):
    phase,case=job;tag=r.label(case);dst=OUT/f'{phase}/public/{tag}.json'
    if dst.exists():return [phase,tag,'cached']
    pk,base,y=get_public(phase,case);sc=scene(phase,case[0]);ep=case[-1];z=clean_input(pk)
    vals={'Base':base,'truth':y};diags={};scores={};configs=bank(phase,case[0],ep)
    for cfg in c.candidates(sc,'GLS'):
        name='GLS:'+cfg['id'];pred,diag=sv.solve_gls(sc,z,ep,cfg)
        vals[name]=pred;diags[name]=diag;scores[name]=metrics(pred,y)
    for name in PARTNERS:
        if name=='GLS':continue
        pred,diag=sv.fit(sc,z,ep,name,configs[name]);vals[name]=pred;diags[name]=diag;scores[name]=metrics(pred,y)
    for cfg in c.candidates(sc,'Scalar-D10'):
        name='Scalar:'+cfg['id'];pred,diag=c.scalar(z,ep,cfg,'Scalar-D10');pred=bounded(pred,z)
        vals[name]=pred;diags[name]=diag;scores[name]=metrics(pred,y)
    arrays(dst.with_suffix('.npz'),**vals);save(dst,dict(phase=phase,case=case,metrics=scores,diagnostics=diags))
    return [phase,tag,'complete']

def select():
    assert_frozen();dst=OUT/'policies.json'
    if dst.exists():return
    assert not any((OUT/ph/'target').exists() for ph in PHASES)
    policies={};stability=[]
    for ph in PHASES:
        policies[ph]={}
        for key in dict.fromkeys(ca[0] for ca in public_cases(ph)):
            policies[ph][key]={};sc=scene(ph,key)
            for ep in [1.,4.]:
                cs=[ca for ca in public_cases(ph) if ca[0]==key and ca[-1]==ep]
                vs=[packet(OUT/f'{ph}/public/{r.label(ca)}.npz') for ca in cs]
                bs=[v['Base'] for v in vs];ys=[v['truth'] for v in vs]
                selected={}
                for method,prefix in [('GLS','GLS:'),('Scalar-D10','Scalar:')]:
                    grid=c.candidates(sc,method)
                    cf=min(grid,key=lambda cfg:(np.mean([metrics(v[prefix+cfg['id']],v['truth'])['rmse'] for v in vs]),cfg['id']))
                    selected[method]=dict(config=cf,public_nrmse=float(np.mean([metrics(v[prefix+cf['id']],v['truth'])['rmse'] for v in vs])))
                ib=inherited(ph,key,ep);old=ib['inherited'];configs=bank(ph,key,ep);configs['GLS']=selected['GLS']['config']
                def pname(name):return 'GLS:'+configs[name]['id'] if name=='GLS' else name
                mixture={name:dict(partner=name,config=configs[name],**choose_weight(bs,[v[pname(name)] for v in vs],ys)) for name in PARTNERS}
                primary=mixture[old['partner']]
                secondary=min(mixture.values(),key=lambda z:(z['public_objective'],z['partner']))
                selected.update(primary=primary,reselected=secondary,inherited=ib,mixture_scores=mixture)
                # Chronological public forward validation: select using first half of blocks, evaluate last half.
                blocks=sorted({ca[-2] for ca in cs});cut=blocks[len(blocks)//2]
                train=[i for i,ca in enumerate(cs) if ca[-2]<cut];test=[i for i,ca in enumerate(cs) if ca[-2]>=cut]
                if train and test:
                    grid=c.candidates(sc,'GLS');cfg=min(grid,key=lambda cfg:(np.mean([metrics(vs[i]['GLS:'+cfg['id']],ys[i])['rmse'] for i in train]),cfg['id']))
                    sub=[]
                    for name in PARTNERS:
                        vn='GLS:'+cfg['id'] if name=='GLS' else name
                        w=choose_weight([bs[i] for i in train],[vs[i][vn] for i in train],[ys[i] for i in train])
                        sub.append(dict(partner=name,prediction=vn,**w))
                    win=min(sub,key=lambda z:(z['public_objective'],z['partner']))
                    held=float(np.mean([metrics(bs[i]+win['weight']*(vs[i][win['prediction']]-bs[i]),ys[i])['rmse'] for i in test]))
                    stability.append(dict(phase=ph,dataset=key,eps=ep,train_cases=len(train),held_cases=len(test),selected=win,held_nrmse=held,held_base=float(np.mean([metrics(bs[i],ys[i])['rmse'] for i in test]))))
                policies[ph][key][str(ep)]=selected
    save(dst,dict(frozen_utc=stamp(),policies=policies,code_hashes=code_hashes(),forward_public=stability))
    print('POLICIES FROZEN',flush=True)

def target_job(job):
    ph,ca=job;tag=r.label(ca);dst=OUT/f'{ph}/target/{tag}.json'
    if dst.exists():return [ph,tag,'cached']
    pk,base,y,refs,ep=get_target(ph,ca);sc=scene(ph,ca[0]);z=clean_input(pk)
    pol=read(OUT/'policies.json')['policies'][ph][ca[0]][str(float(ep))];preds=dict(refs);diags={};cache={}
    def get(name,cfg):
        key=name+':'+cfg['id']
        if key not in cache:
            cache[key],diags[key]=sv.fit(sc,z,ep,name,cfg)
        return cache[key]
    # Primary reuses unchanged selected-family auxiliary arrays if exactly applicable.
    for variant,policy in [('our-completed',pol['primary']),('our-reselected',pol['reselected'])]:
        aux=get(policy['partner'],policy['config']);preds[variant+'-auxiliary']=aux
        preds[variant]=mix(base,aux,policy['weight'],z)
    preds['GLS']=get('GLS',pol['GLS']['config'])
    scalar,sd=c.scalar(z,ep,pol['Scalar-D10']['config'],'Scalar-D10');preds['Scalar-D10']=bounded(scalar,z);diags['Scalar-control']=sd
    # Same old GLS configuration, full solve: distinguishes numerical completion from public reselection.
    oldgls=bank(ph,ca[0],ep)['GLS'];preds['GLS-same-config']=get('GLS',oldgls)
    inp=pk;std=inp.get('std');met={n:metrics(a,y,std) for n,a in preds.items()}
    for n in ['our-completed','our-reselected','GLS','Scalar-D10']:
        assert np.isfinite(preds[n]).all()
        assert np.all(preds[n]>=z['lo'][:,None,None]) and np.all(preds[n]<=z['hi'][:,None,None])
    # This event-level diagnostic is evaluation-only, never input to an estimator or policy.
    srate=float(np.mean(abs(y-z['mu'])>z['rad'][:,:,0,None]))
    arrays(dst.with_suffix('.npz'),truth=y,**preds)
    save(dst,dict(phase=ph,case=ca,eps=ep,metrics=met,diagnostics=diags,
        public_policy_sha=sha(OUT/'policies.json'),truth_node_outside_radius=srate,
        physical_violations={n:int(((a<z['lo'][:,None,None])|(a>z['hi'][:,None,None])).sum()) for n,a in preds.items()},
        report_counts_unchanged=True))
    return [ph,tag,'complete']

def run(mode,workers):
    assert_frozen()
    if mode=='target':assert read(OUT/'policies.json')['code_hashes']==code_hashes()
    jobs=[(ph,ca) for ph in PHASES for ca in (public_cases(ph) if mode=='public' else target_cases(ph))]
    todo=[j for j in jobs if not (OUT/f'{j[0]}/{mode}/{r.label(j[1])}.json').exists()]
    start=time.perf_counter();print('START',mode,len(todo),'workers',workers,flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs={pool.submit(public_job if mode=='public' else target_job,j):j for j in todo}
        errors=[]
        for i,fu in enumerate(concurrent.futures.as_completed(futs)):
            try:res=fu.result()
            except Exception as exc:
                errors.append(dict(job=futs[fu],error=repr(exc),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
            if (i+1)%10==0:print('PROGRESS',mode,i+1,'/',len(todo),'seconds',round(time.perf_counter()-start),flush=True)
    save(OUT/f'{mode}_completion.json',dict(time=stamp(),expected=len(jobs),completed=sum((OUT/f'{ph}/{mode}/{r.label(ca)}.json').exists() for ph,ca in jobs),errors=errors,seconds=time.perf_counter()-start))
    assert not errors
    print('COMPLETE',mode,flush=True)

def worker(mode,chunk,chunks):
    assert_frozen()
    if mode=='target':assert read(OUT/'policies.json')['code_hashes']==code_hashes()
    jobs=[(ph,ca) for ph in PHASES for ca in (public_cases(ph) if mode=='public' else target_cases(ph))][chunk::chunks]
    errors=[];beg=time.perf_counter()
    for i,job in enumerate(jobs):
        try:(public_job if mode=='public' else target_job)(job)
        except Exception as exc:
            errors.append(dict(job=job,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
        if (i+1)%5==0:print('PROGRESS',mode,chunk,i+1,'/',len(jobs),'seconds',round(time.perf_counter()-beg),flush=True)
    save(OUT/f'{mode}_worker_{chunk}.json',dict(expected=len(jobs),completed=sum((OUT/f'{ph}/{mode}/{r.label(ca)}.json').exists() for ph,ca in jobs),errors=errors,seconds=time.perf_counter()-beg))
    assert not errors
    print('COMPLETE',mode,chunk,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--workers',type=int,default=8);ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=8);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select()
    elif a.mode.startswith('worker-'):worker(a.mode.removeprefix('worker-'),a.chunk,a.chunks)
    else:run(a.mode,a.workers)
