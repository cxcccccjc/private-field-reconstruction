"""Descriptive post-evaluation clipping diagnostics, never used by selection."""
from supplement_runtime import *
from external_data import load

def run():
    cases=read(OUT/'external/execution_contract.json')['target_cases'];data={};rows=[]
    assert len(list((OUT/'external/target_results').glob('*.json')))==480
    for case in cases:
        key,se,rep,b,eps=case;tag='_'.join(map(str,case));pk=packet(OUT/f'external/target_packets/{tag}.npz')
        z=packet(OUT/f'external/target_results/{tag}.npz')
        if key not in data:data[key]=load(key)
        world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
        rec=p.draw_records(z['truth'],pk['mu'],data[key],world,int(pk['event_seed']))
        centered=np.empty_like(rec['y'])
        for c,t in np.ndindex(rec['y'].shape[:2]):centered[c,t]=rec['y'][c,t]-np.interp(rec['u'][c,t],m.GRID,pk['mu'][c,t])
        clip=abs(centered)>pk['rad'][:,:,0,None];act=rec['A']
        nodeclip=abs(z['truth']-pk['mu'])>pk['rad'][:,:,0,None]
        row=dict(dataset=key,predictor=se,repetition=rep,block=b,eps=eps,
            active_clip_fraction=float(clip[act].mean()),query_clip_fraction=float(nodeclip.mean()),
            radius_mean=float(pk['rad'][:,:,0].mean()),public_nrmse=metrics(pk['mu'],z['truth'])['rmse'])
        for name in ['Base','auxiliary','our']:row[name+'_nrmse']=metrics(z[name],z['truth'])['rmse']
        rows.append(row)
    df=pd.DataFrame(rows);dest=OUT/'external/analysis';df.to_csv(dest/'clipping_cases.csv',index=False)
    df.groupby(['dataset','eps'],as_index=False)[['active_clip_fraction','query_clip_fraction','radius_mean','public_nrmse','Base_nrmse','auxiliary_nrmse','our_nrmse']].mean().to_csv(dest/'clipping_summary.csv',index=False)
    save(dest/'diagnostic_scope.json',dict(created_utc=stamp(),post_evaluation_descriptive=True,
        no_policy_or_model_change=True,role='Explain the public-center/radius operating regime; current raw events are reconstructed only for evaluation diagnostics, never passed to estimators. Clipping association is not causal attribution.'))
    print('CLIPPING DIAGNOSTICS COMPLETED',flush=True)

if __name__=='__main__':run()
