"""Stronger GLS control: independently select the refined solver on public data."""
from fresh_runtime import *
import core
import argparse

def register():
    dst=OUT/'external/gls_refit_amendment.json'
    if dst.exists():return read(dst)
    assert not (OUT/'external/policies.json').exists()
    assert not list((OUT/'external/target_contexts').glob('*'))
    cfg=read(OUT/'external/execution_contract.json')
    item=dict(registered_utc=stamp(),target_predictions_exist=False,
        reason='Old-environment solver audit showed that lower GLS objective need not improve prediction. Therefore add a publicly reselected refined-GLS control to remove dependence on early-stop hyperparameter choice. This uses no external target outcomes and changes no our setting.',
        public_cases=cfg['public_cases'],grids={k:v['GLS'] for k,v in cfg['control_grids'].items()},
        rule='Same candidate grid and public cases as GLS160; solve each candidate with the fixed refinement recipe. Select by mean public episode NRMSE, config-id tie break. Report both fixed-config refinement and separately reselected refinement.',
        recipe=read(core.OLD/'contract.json')['solver'],code_sha=sha(__file__))
    save(dst,item);return item

def run(chunk,chunks):
    cfg=register()
    for j,case in enumerate(cfg['public_cases'][chunk::chunks]):
        key,se,rep,b,ep=case;tag='_'.join(map(str,case));dst=OUT/f'external/strict_public/{tag}.json'
        if dst.exists():continue
        src=OUT/f'external/public_packets/{tag}.npz';res=OUT/f'external/public_results/{tag}.json'
        while not res.exists():time.sleep(5)
        pk=packet(src);truth=packet(res.with_suffix('.npz'))['truth'];sc=read(OUT/'contract.json')['datasets'][key]['source_scene']
        rows=[];preds={}
        for conf in cfg['grids'][key]:
            with physical_bounds(sc,pk['lo'],pk['hi']):old,new,diag=gls_refined(sc,pk,ep,conf)
            old_pred=packet(res.with_suffix('.npz'))['GLS:'+conf['id']]
            assert np.max(abs(old-old_pred))<1e-9
            rows.append(dict(config=conf,**metrics(new,truth),diagnostic=diag));preds[conf['id']]=new
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),**preds)
        save(dst,dict(case=case,scores=rows));print('STRICT PUBLIC',chunk,j,tag,flush=True)
    save(OUT/f'external/strict_public_worker_{chunk}.json',dict(complete=True))

def select():
    cfg=register();dst=OUT/'external/gls_refit_policies.json'
    if dst.exists():return
    assert not list((OUT/'external/target_contexts').glob('*'))
    result={};allrows=[]
    for key,grid in cfg['grids'].items():
        result[key]={}
        for eps in [1.,4.]:
            vals=[read(OUT/f'external/strict_public/{"_".join(map(str,c))}.json') for c in cfg['public_cases'] if c[0]==key and c[-1]==eps]
            rows=[]
            for conf in grid:
                scores=[next(x['rmse'] for x in z['scores'] if x['config']['id']==conf['id']) for z in vals]
                rows.append(dict(dataset=key,eps=eps,config=conf,public_nrmse=float(np.mean(scores))))
            picked=min(rows,key=lambda z:(z['public_nrmse'],z['config']['id']));result[key][str(eps)]=picked
            allrows.extend(rows)
    save(dst,dict(frozen_utc=stamp(),target_predictions_exist=False,policies=result,scores=allrows,
        amendment_sha=sha(OUT/'external/gls_refit_amendment.json')))
    print('REFINED GLS PUBLIC POLICIES FROZEN',flush=True)

def target(chunk,chunks):
    cfg=read(OUT/'external/execution_contract.json');pol=read(OUT/'external/gls_refit_policies.json')['policies']
    for j,case in enumerate(cfg['target_cases'][chunk::chunks]):
        key,se,rep,b,ep=case;tag='_'.join(map(str,case));dst=OUT/f'external/gls_reselected/{tag}.json'
        if dst.exists():continue
        src=OUT/f'external/target_packets/{tag}.npz';res=OUT/f'external/target_results/{tag}.json'
        while not res.exists():time.sleep(5)
        pk=packet(src);truth=packet(res.with_suffix('.npz'))['truth'];sc=read(OUT/'contract.json')['datasets'][key]['source_scene']
        with physical_bounds(sc,pk['lo'],pk['hi']):old,new,diag=gls_refined(sc,pk,ep,pol[key][str(ep)]['config'])
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),prediction=new)
        save(dst,dict(case=case,method='GLS-refit',metrics=metrics(new,truth,pk['std']),diagnostic=diag,policy_sha=sha(OUT/'external/gls_refit_policies.json')))
        if j%10==0:print('GLS RESELECTED TARGET',chunk,j,tag,flush=True)
    save(OUT/f'external/gls_reselected_worker_{chunk}.json',dict(complete=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--phase',default='fresh');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select()
    elif a.mode=='strict_target':target(a.chunk,a.chunks)
    else:run(a.chunk,a.chunks)
