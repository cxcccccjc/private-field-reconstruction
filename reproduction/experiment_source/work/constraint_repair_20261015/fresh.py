"""Predeclared public selection, policy freeze, then external target evaluation."""
from fresh_runtime import *
from fresh_data import load
from baseline_validation import encode_pckv_all, decode_pckv_author, load_selection, predict_author
from experiment_io import query_times
import argparse
import core
from regression import make_aux, assemble, weight, VARIANTS

PARTNERS=['GLS','Scalar-D10',r.t.METHOD,'previous_GLS','previous_NLL','candidate','candidate_NLL']
AUTHOR_NAMES=['TIME-DMF','TTDI']

def label(case):return '_'.join(map(str,case))

def configurations(sc,eps):
    k=str(float(eps));configs={}
    for name in PARTNERS:
        if name in ['GLS','Scalar-D10']:cf=read(c.OUT/'chosen.json')['policies'][sc][k][name]
        elif name==r.t.METHOD:cf=read(q.OUT/'controls_chosen.json')['policies'][sc][k][name]
        elif name.startswith('previous'):cf=read(r.x.OUT/'previous_chosen.json')['policies'][sc][k][name]
        else:cf=read(q.OUT/'chosen.json')['policies'][sc][k][name]
        configs[name]=cf
    return configs

def author_configs(sc,eps,name):
    old=copy.deepcopy(load_selection(sc,'neural','views')['neural'][str(float(eps))][name])
    assert old['config']['epochs']==1500
    # Both public bases receive the same new calibration data; no test-dependent grid.
    return [dict(id=context,public_base=context,config=copy.deepcopy(old['config']))
            for context in ['raw','calibrated']]

def register():
    dst=OUT/'external/execution_contract.json'
    if dst.exists():return read(dst)
    assert not list((OUT/'external/target_results').glob('*.json'))
    cfg=read(OUT/'contract.json');public=[];target=[];library={};grids={};authors={}
    for key,dm in cfg['datasets'].items():
        sc=dm['source_scene'];meta=read(OUT/f'external/data/{key}.json')
        library[key]={str(ep):configurations(sc,ep) for ep in cfg['reports']['epsilons']}
        grids[key]={name:c.candidates(sc,name) for name in ['Scalar-D10','Scalar-D6','GLS']}
        authors[key]={str(ep):{n:author_configs(sc,ep,n) for n in AUTHOR_NAMES} for ep in cfg['reports']['epsilons']}
        for phase,jobs in [('public',public),('test',target)]:
            jobs.extend([[key,se,rep,b,ep] for se in cfg['predictors']['seeds']
                for rep in cfg['reports']['repetitions'] for b in range(len(meta['starts'][phase]))
                for ep in cfg['reports']['epsilons']])
    ec=dict(created_utc=stamp(),contract_sha=sha(OUT/'contract.json'),public_cases=public,target_cases=target,
        auxiliary_library=library,control_grids=grids,author_grids=authors,
        author_extension='Registered before target predictions: TIME-DMF and TTDI original source architectures and 1500-epoch functional-MSE training on identical D10 reports. Publicly choose raw versus bias-calibrated base from two configurations; retain inherited architecture, optimizer and output regularization. Both receive all new public cases. Not a global architecture search.',
        author_seed='Same fit seed for both public-base candidates, all target variants; never truth-based initialization.',
        pckv='PCKV-GRR+public-prior: all-worker 4/7-cell exclusive residual encoding, original corrected frequency/value aggregation, public K selection. Four-cell generalization uses identical Algorithm4 algebra with D=10.',
        source_hashes={str(v.relative_to(ROOT)):sha(v) for v in r.dependencies()},
        code_hashes={v.name:sha(v) for v in Path(__file__).parent.glob('*.py')})
    save(dst,ec);print('REGISTERED',len(public),'public;',len(target),'target; target unopened',flush=True)
    return ec

def fit_candidate(sc,pk,eps,name,conf):
    t0=time.perf_counter()
    if name=='GLS':
        with physical_bounds(sc,pk['lo'],pk['hi']):pred,diag=c.gls(sc,pk,eps,conf)
    elif name=='Scalar-D10':pred,diag=c.scalar(pk,eps,conf,name)
    else:pred,diag=r.fit_aux({k:pk[k] for k in u.ALLOWLIST},eps,dict(partner=name,config=conf))
    return np.clip(pred,pk['lo'][:,None,None],pk['hi'][:,None,None]),dict(seconds=time.perf_counter()-t0,fit=diag)

def pckv4(counts,mu,R,eps):
    # PCKV corrected frequency and clipped positive/negative count aggregation.
    C,T,D=counts.shape;K=D//2-1;N=counts.sum(-1);assert K==4
    q0=1/(np.exp(eps)+D-1);lam=1-D*q0;pairs=counts.reshape(C,T,K+1,2)
    f=np.clip((pairs.sum(-1)-2*N[...,None]*q0)/(N[...,None]*lam),1/N[...,None],1.)
    nn=np.clip((pairs-N[...,None,None]*q0)/lam,0,N[...,None,None]*f[...,None])
    means=(nn[...,0]-nn[...,1])/(N[...,None]*f)
    node=np.minimum(K-1,(m.GRID*K).astype(int))
    return mu+R[...,None]*means[:,:,:K][:,:,node]

def make_packet(case,phase,dd):
    key,se,rep,b,eps=case;ctx=packet(OUT/f'external/{phase}_contexts/{key}_{se}_{b}.npz')
    root=read(OUT/'contract.json')['reports']['seed_root'];keys=list(read(OUT/'contract.json')['datasets'])
    es,cs,fs=[int(z) for z in np.random.SeedSequence([root,keys.index(key),se,rep,b,int(eps),0 if phase=='public' else 1]).generate_state(3)]
    world=dict(N=2048,rho=.6,alpha=0.,eps=eps,attack='positive')
    rec=p.draw_records(ctx['truth'],ctx['mu'],dd,world,es)
    pk,_=p.GENERALIZED_ENCODE(rec,ctx['mu'],dd,ctx['R'],world,cs,'comp','residual')
    pk.update({k:ctx[k] for k in ['mu','errors','pvar','lo','hi','std','start']})
    pk['counts6']=d.encode(rec,ctx['mu'],ctx['R'],eps,cs,bins=2)
    pk['pckv4counts']=d.encode(rec,ctx['mu'],ctx['R'],eps,cs,bins=4)
    pk['pckv7counts']=encode_pckv_all(rec,ctx['mu'],dd,ctx['R'],world,cs,centered=True)
    pk['fit_seed']=np.asarray(fs);pk['event_seed']=np.asarray(es);pk['codec_seed']=np.asarray(cs)
    assert pk['counts'].shape[-2:]==(2,10) and np.all(pk['counts'].sum(-1)==pk['ng'])
    # Reconstructing records/packet is deterministic, and every encoder is exclusive.
    return pk,ctx['truth']

def common_preds(pk,eps):
    return {'public':pk['mu'],'public-bias':pk['mu']+pk['errors'].mean(0),
            'PCKV4':pckv4(pk['pckv4counts'],pk['mu'],pk['rad'][:,:,0],eps),
            'PCKV7':decode_pckv_author(pk['pckv7counts'],pk['mu'],pk['rad'][:,:,0],eps)}

def run_public(chunk,chunks,pilot=False):
    cfg=register();jobs=cfg['public_cases'];cache={}
    if pilot:jobs=jobs[:1]
    for j,case in enumerate(jobs[chunk::chunks]):
        key,se,rep,b,eps=case;tag=label(case);dst=OUT/f'external/public_results/{tag}.json'
        if dst.exists():continue
        if key not in cache:cache[key]=load(key)
        dd=cache[key];sc=dd['name'];t0=time.perf_counter();pk,truth=make_packet(case,'public',dd)
        preds=common_preds(pk,eps);diags={};scores={}
        preds['Base'],diags['Base']=base_fit(sc,pk,eps,int(pk['fit_seed']))
        for name,conf in cfg['auxiliary_library'][key][str(eps)].items():
            preds['aux:'+name],diags['aux:'+name]=fit_candidate(sc,pk,eps,name,conf)
        for name,configs in cfg['control_grids'][key].items():
            scores[name]=[]
            for conf in configs:
                namekey=name+':'+conf['id']
                if name=='Scalar-D6':pred,diag=d.scalar(pk,pk['counts6'],eps,conf)
                else:pred,diag=fit_candidate(sc,pk,eps,name,conf)
                pred=np.clip(pred,pk['lo'][:,None,None],pk['hi'][:,None,None]);preds[namekey]=pred
                scores[name].append(dict(config=conf,**metrics(pred,truth)))
        for name in AUTHOR_NAMES:
            scores[name]=[]
            for conf in cfg['author_grids'][key][str(eps)][name]:
                start=time.perf_counter()
                pred,diag=predict_author(name,pk['counts'],pk['mu'],pk['rad'],pk['centers'],eps,list(pk['views']),pk['errors'],conf,
                    seed=int(pk['fit_seed']),times=query_times(dd,int(pk['start'])))
                pred=np.clip(pred,pk['lo'][:,None,None],pk['hi'][:,None,None]);preds[name+':'+conf['id']]=pred
                scores[name].append(dict(config=conf,**metrics(pred,truth),seconds=time.perf_counter()-start))
        preds={n:np.clip(z,pk['lo'][:,None,None],pk['hi'][:,None,None]) for n,z in preds.items()}
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=truth,**preds)
        pdst=OUT/f'external/public_packets/{tag}.npz';pdst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(pdst,**pk)
        save(dst,dict(case=case,scores=scores,diagnostics=diags,seconds=time.perf_counter()-t0,
            metrics={n:metrics(z,truth,pk['std']) for n,z in preds.items()}))
        print('PUBLIC',chunk,j,tag,round(time.perf_counter()-t0,1),'s',flush=True)
    if not pilot:save(OUT/f'external/public_worker_{chunk}.json',dict(complete=True,cases=len(jobs[chunk::chunks])))

def select():
    cfg=register();dest=OUT/'external/policies.json'
    if dest.exists():print('POLICIES ALREADY FROZEN');return
    assert not list((OUT/'external/target_contexts').glob('*'))
    policies={};score_rows=[]
    for key in cfg['auxiliary_library']:
        policies[key]={}
        for eps in [1.,4.]:
            cases=[x for x in cfg['public_cases'] if x[0]==key and x[-1]==eps]
            recs=[read(OUT/f'external/public_results/{label(x)}.json') for x in cases]
            vals=[packet(OUT/f'external/public_results/{label(x)}.npz') for x in cases]
            error=np.concatenate([(z['Base']-z['truth']).ravel() for z in vals]);mse=float(np.mean(error**2));cands=[]
            for name in PARTNERS:
                delta=np.concatenate([(z['aux:'+name]-z['Base']).ravel() for z in vals]);den=float(np.mean(delta**2));cross=float(np.mean(error*delta))
                w=float(np.clip(-cross/(den+.05*mse),0,1)) if den+.05*mse else 0.
                obj=float(np.mean((error+w*delta)**2)+.05*mse*w*w)
                cands.append(dict(partner=name,weight=w,public_objective=obj,original_mse=mse,cross=cross,disagreement=den,
                    config=cfg['auxiliary_library'][key][str(eps)][name]))
            picked=min(cands,key=lambda z:(z['public_objective'],z['partner']));pol={'our':picked}
            for name in ['Scalar-D10','Scalar-D6','GLS']+AUTHOR_NAMES:
                confs=cfg['control_grids'][key][name] if name in cfg['control_grids'][key] else cfg['author_grids'][key][str(eps)][name]
                rows=[]
                for conf in confs:
                    v=float(np.mean([z['metrics'][name+':'+conf['id']]['rmse'] for z in recs]))
                    rows.append(dict(dataset=key,eps=eps,method=name,config=conf,public_nrmse=v))
                choice=min(rows,key=lambda z:(z['public_nrmse'],z['config']['id']));pol[name]=choice['config'];score_rows.extend(rows)
            pscore={str(k):float(np.mean([z['metrics']['PCKV'+str(k)]['rmse'] for z in recs])) for k in [4,7]}
            pol['PCKV']=dict(cells=int(min(pscore,key=lambda k:(pscore[k],int(k)))),public_nrmse=pscore)
            pol['public_cases']=len(cases);policies[key][str(eps)]=pol
            score_rows.extend([dict(dataset=key,eps=eps,method='our',**z) for z in cands])
    assets={str(x.relative_to(ROOT)):sha(x) for x in (OUT/'external/models').glob('*/*') if x.is_file()}
    save(dest,dict(frozen_utc=stamp(),policies=policies,public_cases=len(cfg['public_cases']),target_predictions_exist=False,
        execution_contract_sha=sha(OUT/'external/execution_contract.json'),model_assets=assets,
        public_result_hashes={str(x.relative_to(ROOT)):sha(x) for x in (OUT/'external/public_results').glob('*') if x.is_file()}))
    save(OUT/'external/public_selection_scores.json',score_rows)
    print('POLICIES FROZEN BEFORE TARGET',json.dumps(policies,default=p.json_default),flush=True)

def target_contexts():
    frozen=read(OUT/'external/repair_policies.json');assert frozen['core_sha']==sha(Path(core.__file__))
    pol=read(OUT/'external/policies.json');cfg=read(OUT/'contract.json');import residual_prior
    for key in cfg['datasets']:
        dd=load(key);meta=read(OUT/f'external/data/{key}.json');residual_prior.install_for_scene(dd['name'])
        for seed in cfg['predictors']['seeds']:
            dest=OUT/f'external/models/{key}_{seed}'
            net=dp.TimePrior(dd['y'].shape[1]);net.load_state_dict(torch.load(dest/'model.pt',map_location='cpu',weights_only=True));net.eval()
            cal=packet(dest/'calibration.npz')
            for b,s in enumerate(meta['starts']['test']):
                path=OUT/f'external/target_contexts/{key}_{seed}_{b}.npz'
                if path.exists():continue
                truth,mu=dp.episode(dd,net,s);path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,truth=truth,mu=mu,start=s,**cal)
    save(OUT/'external/target_contexts_created.json',dict(created_utc=stamp(),policy_sha=sha(OUT/'external/policies.json')))
    print('TARGET CONTEXTS CREATED AFTER POLICY FREEZE',flush=True)

def run_target(chunk,chunks):
    cfg=read(OUT/'external/execution_contract.json');pol=read(OUT/'external/policies.json')['policies'];cache={}
    assert read(OUT/'external/target_contexts_created.json')['policy_sha']==sha(OUT/'external/policies.json')
    for j,case in enumerate(cfg['target_cases'][chunk::chunks]):
        key,se,rep,b,eps=case;tag=label(case);dst=OUT/f'external/target_results/{tag}.json'
        if dst.exists():continue
        if key not in cache:cache[key]=load(key)
        dd=cache[key];sc=dd['name'];policy=pol[key][str(eps)];t0=time.perf_counter();pk,truth=make_packet(case,'target',dd)
        preds=common_preds(pk,eps);diags={};preds={'public':preds['public'],'public-bias':preds['public-bias'],'PCKV-GRR+public-prior':preds['PCKV'+str(policy['PCKV']['cells'])]}
        preds['Base'],diags['Base']=base_fit(sc,pk,eps,int(pk['fit_seed']))
        preds['auxiliary'],diags['auxiliary']=fit_candidate(sc,pk,eps,policy['our']['partner'],policy['our']['config'])
        preds['our']=preds['Base']+policy['our']['weight']*(preds['auxiliary']-preds['Base'])
        repair=read(OUT/'external/repair_policies.json');assert repair['core_sha']==sha(Path(core.__file__))
        rp=repair['policies'][key][str(eps)];aux,ddg=make_aux(pk,sc,eps,rp['inherited'],list(VARIANTS))
        preds.update(assemble(preds['Base'],aux,preds['our'],pk,rp));diags['repair']=ddg
        preds['Scalar-D10'],diags['Scalar-D10']=fit_candidate(sc,pk,eps,'Scalar-D10',policy['Scalar-D10'])
        preds['Scalar-D6'],diags['Scalar-D6']=d.scalar(pk,pk['counts6'],eps,policy['Scalar-D6'])
        with physical_bounds(sc,pk['lo'],pk['hi']):
            preds['GLS160'],preds['GLS-refined'],diags['GLS-refined']=gls_refined(sc,pk,eps,policy['GLS'])
        for name in AUTHOR_NAMES:
            start=time.perf_counter()
            preds[name],diag=predict_author(name,pk['counts'],pk['mu'],pk['rad'],pk['centers'],eps,list(pk['views']),pk['errors'],policy[name],
                seed=int(pk['fit_seed']),times=query_times(dd,int(pk['start'])))
            diags[name]=dict(seconds=time.perf_counter()-start,fit=diag)
        preds={n:np.clip(z,pk['lo'][:,None,None],pk['hi'][:,None,None]) for n,z in preds.items()}
        assert all(np.isfinite(z).all() for z in preds.values())
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=truth,**preds)
        pdst=OUT/f'external/target_packets/{tag}.npz';pdst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(pdst,**pk)
        save(dst,dict(case=case,metrics={n:metrics(z,truth,pk['std']) for n,z in preds.items()},diagnostics=diags,
            seconds=time.perf_counter()-t0,policy_sha=sha(OUT/'external/policies.json'),repair_policy_sha=sha(OUT/'external/repair_policies.json')))
        print('TARGET',chunk,j,tag,round(time.perf_counter()-t0,1),'s',flush=True)
    save(OUT/f'external/target_worker_{chunk}.json',dict(complete=True,cases=len(cfg['target_cases'][chunk::chunks])))


def repair_public(chunk,chunks):
    cfg=read(OUT/'external/execution_contract.json');pol=read(OUT/'external/policies.json')['policies']
    for j,ca in enumerate(cfg['public_cases'][chunk::chunks]):
        key,se,rep,b,eps=ca;dst=OUT/f'external/repair_public/{label(ca)}.json'
        if dst.exists():continue
        inp=packet(OUT/f'external/public_packets/{label(ca)}.npz');sc=read(OUT/'contract.json')['datasets'][key]['source_scene']
        preds,diags=make_aux(inp,sc,eps,pol[key][str(eps)]['our'],list(VARIANTS))
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),**preds)
        save(dst,dict(case=ca,diagnostics=diags));print('REPAIR PUBLIC',chunk,j,label(ca),flush=True)

def repair_select():
    dst=OUT/'external/repair_policies.json'
    if dst.exists():return
    assert not list((OUT/'external/target_contexts').glob('*'))
    cfg=read(OUT/'external/execution_contract.json');old=read(OUT/'external/policies.json')['policies'];policies={}
    for key in old:
        policies[key]={}
        for eps in [1.,4.]:
            cs=[ca for ca in cfg['public_cases'] if ca[0]==key and ca[-1]==eps]
            vals=[packet(OUT/f'external/public_results/{label(ca)}.npz') for ca in cs]
            ins=[packet(OUT/f'external/public_packets/{label(ca)}.npz') for ca in cs]
            aux=[packet(OUT/f'external/repair_public/{label(ca)}.npz') for ca in cs]
            pol=dict(inherited=old[key][str(eps)]['our'],weights={})
            for name,(a,k,h) in VARIANTS.items():
                base=[core.guarded_base(v['Base'],inp,k) if h else v['Base'] for v,inp in zip(vals,ins)]
                pol['weights'][name]=weight(base,[z[name] for z in aux],[z['truth'] for z in vals])
            policies[key][str(eps)]=pol
    save(dst,dict(frozen_utc=stamp(),policies=policies,target_contexts_exist=False,
        core_sha=sha(Path(core.__file__)),legacy_policy_sha=sha(OUT/'external/policies.json'),
        code_hashes={v.name:sha(v) for v in Path(__file__).parent.glob('*.py')}))
    print('FRESH REPAIR POLICIES FROZEN BEFORE TARGET',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--phase',default='fresh');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='public':run_public(a.chunk,a.chunks)
    elif a.mode=='pilot':run_public(0,1,True)
    elif a.mode=='select':select()
    elif a.mode=='contexts':target_contexts()
    elif a.mode=='target':run_target(a.chunk,a.chunks)
    elif a.mode=='repair_public':repair_public(a.chunk,a.chunks)
    elif a.mode=='repair_select':repair_select()
