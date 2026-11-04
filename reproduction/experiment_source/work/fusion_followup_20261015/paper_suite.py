from followup_common import *
import argparse, copy
import pandas as pd
def register():
    assert not (OUT/'paper_suite/contract.json').exists();jobs=[]
    sup=ROOT/'outputs/residual_supplement_20261013/results'
    for path in sorted(sup.glob('*/diagnostic_*.json')):
        z=read(path);row=z['metric'];key=path.stem.removeprefix('diagnostic_')
        jobs.append(dict(family='supplement',metadata=row,packet=str(path.with_name('packet_'+key+'.npz').relative_to(ROOT)),
            prediction=str(path.with_name('prediction_'+key+'.npz').relative_to(ROOT)),old_key='our'))
    for path in sorted((ROOT/'outputs/residual_acquisition_mismatch_20261013/cases').glob('*/metrics_*.json')):
        row=read(path)['row'];key=path.stem.removeprefix('metrics_')
        jobs.append(dict(family='acquisition_mismatch',metadata=row,packet=str(path.with_name('packet_'+key+'.npz').relative_to(ROOT)),
            prediction=str(path.with_name('predictions_'+key+'.npz').relative_to(ROOT)),old_key='our_residual_primary'))
    base=ROOT/'outputs/residual_native_acquisition_20261013'
    for path in sorted((base/'results').glob('*_our.json')):
        row=read(path)['row'];key=path.stem.removesuffix('_our')
        jobs.append(dict(family='native',metadata=row,packet=str((base/'packets'/f'{key}.npz').relative_to(ROOT)),prediction=str(path.with_suffix('.npz').relative_to(ROOT)),old_key='prediction'))
    assert len([v for v in jobs if v['family']=='supplement'])==1980
    assert len([v for v in jobs if v['family']=='acquisition_mismatch'])==720
    assert len([v for v in jobs if v['family']=='native'])==120
    for v in jobs:
        for field in ['packet','prediction']:
            assert (ROOT/v[field]).exists();v[field+'_sha']=r.sha(ROOT/v[field])
    save(OUT/'paper_suite/contract.json',dict(created_utc=stamp(),cases=jobs,
        expected_cases=len(jobs),frozen_endpoint_policies=True,
        original='Exactly reuse earlier pure-residual outputs; no baseline or older manuscript overwrite.',
        our='Reconstruct one auxiliary on the identical counts and context; apply source frozen public weight. New eps .5/2 use newly preceding-public-calibrated policies.',
        scope='Complete retained sensitivity, attacks, caps, causal prefixes, acquisition mismatches and native-timestamp packets. Conditions unchanged; 2820 comparisons.',
        main_literature='Reuse verified full1800-case primary table and600-case strong-control table; no fabricated fresh baselines.',
        no_extra_releases=True,source_sha=r.sha(__file__)))
    print('PAPER SUITE REGISTERED',len(jobs),flush=True)
def run(chunk,chunks):
    cfg=read(OUT/'paper_suite/contract.json');pol=read(OUT/'calibration/policies.json')['policies'];fc=frozen()
    for i in list(range(len(cfg['cases'])))[chunk::chunks]:
        job=cfg['cases'][i];dst=OUT/f'paper_suite/results/{i:05d}.json'
        if dst.exists():continue
        row=job['metadata'];sc=row['scene'];eps=float(row['eps']);pk=packet(ROOT/job['packet']);prev=packet(ROOT/job['prediction'])
        if 'lo' not in pk:pk.update(r.bounds(sc))
        truth=prev['truth'] if 'truth' in prev else pk['truth'];old=prev[job['old_key']]
        assert truth.shape==old.shape and np.isfinite(old).all()
        inp={k:pk[k] for k in u.ALLOWLIST}
        choice=pol[sc][str(eps)];st=time.perf_counter()
        if choice['partner']=='GLS':aux,diag=d.c.gls(sc,{**inp,'pvar':pk['pvar']},eps,choice['config'])
        elif choice['partner']=='Scalar-D10':aux,diag=d.c.scalar({**inp,'pvar':pk['pvar']},eps,choice['config'],'Scalar-D10')
        else:aux,diag=r.fit_aux(inp,eps,choice)
        aux=np.clip(aux,inp['lo'][:,None,None],inp['hi'][:,None,None]);elapsed=time.perf_counter()-st
        new=old+pol[sc][str(eps)]['weight']*(aux-old)
        preds=dict(original=old,our=new,auxiliary=aux)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=truth,**preds)
        rows={}
        for name,v in preds.items():
            rows[name]=metrics(v,truth)
            rows[name].update(shape_rmse=float(np.sqrt(np.mean(((v-truth)-(v-truth).mean(-1,keepdims=True))**2))),
                increment_rmse=float(np.sqrt(np.mean((np.diff(v,axis=-1)-np.diff(truth,axis=-1))**2))),
                latest_window_rmse=float(np.sqrt(np.mean((v[:,-1]-truth[:,-1])**2))))
        assert abs(rows['original']['rmse']-float(row['rmse']))<1e-10
        save(dst,dict(index=i,family=job['family'],metadata=row,metrics=rows,auxiliary_seconds=elapsed,auxiliary_diagnostic=diag,
            original_recomputed_metric_match=True,policy=pol[sc][str(eps)],packet_sha=job['packet_sha']))
        if i//chunks%20==0:print('PAPER',chunk,i,len(cfg['cases']),job['family'],flush=True)
    save(OUT/f'paper_suite/worker_{chunk}.json',dict(complete=True,cases=len(cfg['cases'][chunk::chunks])))

def strong_register():
    assert not (OUT/'strong_fresh/contract.json').exists();fc=frozen()
    cases=[v for v in fc['cases'] if v[-1] in [0,3]]
    assert len(cases)==1368
    pol=read(ROOT/'outputs/strong_controls_public_pair_20261015/contract.json')['policies']
    save(OUT/'strong_fresh/contract.json',dict(created_utc=stamp(),cases=cases,policies=pol,
        purpose='Fresh matched strong controls on all38 episodes, three predictors and two new report repetitions.',
        methods=['original','our','Scalar-D10','GLS','Scalar-D6'],frozen_policies=True,
        fairness='D10 counts identical; D6 re-encodes the exact same underlying acquired events, same full-event epsilon and full population. Exclusive protocols.',
        repeats_are_not_independent_episodes=True,source_sha=r.sha(__file__)))
    print('STRONG FRESH REGISTERED',len(cases),flush=True)
def strong_run(chunk,chunks):
    cfg=read(OUT/'strong_fresh/contract.json');fc=frozen();data={}
    for j,case in enumerate(cfg['cases'][chunk::chunks]):
        key='_'.join(map(str,case));dst=OUT/f'strong_fresh/results/{key}.json'
        if dst.exists():continue
        sc,prior,rep,b,wi=case;pk=packet(HOUR/f'packets/{key}.npz');world=fc['worlds'][wi];eps=float(world['eps']);choices=cfg['policies'][sc][str(eps)]
        if sc not in data:data[sc]=p.scene_data(sc)
        dd=data[sc];rec=p.draw_records(pk['truth'],pk['mu'],dd,world,int(pk['event_seed']))
        repro,_=p.GENERALIZED_ENCODE(rec,pk['mu'],dd,pk['R'],world,int(pk['codec_seed']),'comp','residual')
        assert all(np.array_equal(repro[k],pk[k]) for k in ['counts','rad','centers','ng','views'])
        six=d.encode(rec,pk['mu'],pk['rad'][:,:,0],eps,int(pk['codec_seed']),bins=2)
        inp={k:pk[k] for k in ['counts','mu','rad','centers','ng','views','pvar','errors']};diags={};preds={}
        for name in ['Scalar-D10','GLS','Scalar-D6']:
            st=time.perf_counter()
            if name=='Scalar-D10':pred,diag=d.c.scalar(inp,eps,choices[name],name)
            elif name=='GLS':pred,diag=d.c.gls(sc,inp,eps,choices[name])
            else:pred,diag=d.scalar({k:inp[k] for k in ['mu','rad','pvar','errors']},six,eps,choices[name])
            preds[name]=np.clip(pred,pk['lo'][:,None,None],pk['hi'][:,None,None]);diags[name]=dict(seconds=time.perf_counter()-st,fit=diag)
        old=packet(HOUR/f'results/{key}.npz');preds.update(original=old['original'],our=old['our'])
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=pk['truth'],counts6=six,**preds)
        save(dst,dict(case=case,metrics={k:metrics(v,pk['truth']) for k,v in preds.items()},diagnostics=diags,d10_replay_exact=True,policies=choices))
        if j%20==0:print('STRONG',chunk,j,len(cfg['cases'][chunk::chunks]),flush=True)
    save(OUT/f'strong_fresh/worker_{chunk}.json',dict(complete=True,cases=len(cfg['cases'][chunk::chunks])))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='strong_register':strong_register()
    elif a.mode=='strong':strong_run(a.chunk,a.chunks)
    else:run(a.chunk,a.chunks)
