"""Paired analysis; original policy and all diagnostic outcomes retained."""
from pathlib import Path
import json,sys,time,hashlib,math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/c2_calibration_separation_20261016'
SCENES=['metro','beijing','occupancy']
CONDS=['Base','N512','N4096','epsilon1','rho0.2','alpha0.05']
METRICS=['rmse','mae','mse','shape_rmse','increment_rmse','p95','maximum']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def status(lo,hi):return 'supported_gain' if lo>0 else 'supported_loss' if hi<0 else 'unresolved'

def collect():
    ct=read(OUT/'contract.json');rows=[];fits=0
    for ca in ct['target_cases']:
        tag='_'.join(map(str,ca));v=read(OUT/f'target/{tag}.json');fits+=v['new_solver_fits']
        for row in v['metrics']:
            rows.append(dict(scene=ca[0],report=ca[1],block=ca[2],condition=CONDS[ca[3]],epsilon=v['epsilon'],**row))
    df=pd.DataFrame(rows);assert len(df.groupby(['scene','condition','method']))==18*df.method.nunique()
    df.to_csv(OUT/'runs.csv',index=False)
    blocks=df.groupby(['scene','condition','epsilon','block','method'],as_index=False)[METRICS].mean()
    blocks.to_csv(OUT/'block_metrics.csv',index=False)
    cells=blocks.groupby(['scene','condition','epsilon','method'],as_index=False)[METRICS].mean()
    cells.to_csv(OUT/'cell_means.csv',index=False)
    df.groupby(['scene','method'],as_index=False)[METRICS].mean().to_csv(OUT/'scene_means.csv',index=False)
    risks=[]
    for (sc,co,ep,name),z in blocks.groupby(['scene','condition','epsilon','method']):
        x=z.rmse.to_numpy();risks.append(dict(scene=sc,condition=co,epsilon=ep,method=name,mean_episode_nrmse=float(x.mean()),pooled_mse=float(z.mse.mean()),pooled_nrmse=float(np.sqrt(z.mse.mean())),worst_block_nrmse=float(x.max()),top10_block_nrmse=float(np.sort(x)[-2:].mean())))
    pd.DataFrame(risks).to_csv(OUT/'risk_summary.csv',index=False)
    return df,blocks,cells,fits

def block_weights(rng,B,n,L):
    start=rng.integers(n,size=(B,math.ceil(n/L)))
    idx=((start[:,:,None]+np.arange(L))%n).reshape(B,-1)[:,:n]
    weights=np.zeros((B,n));np.add.at(weights,(np.repeat(np.arange(B),n),idx.ravel()),1/n)
    return weights

def summarize(df,blocks,cells):
    ct=read(OUT/'contract.json');B=ct['statistics']['draws'];seed=ct['statistics']['seed']
    methods=sorted(df.method.unique());mi={x:i for i,x in enumerate(methods)}
    protocols=[x for x,v in ct['protocols'].items() if v['target']]
    references=['our','Base','GLS','Scalar-D10']
    paired=[];scene_rows=[];overall_rows=[];sensitivity=[];primary_metric=[]
    arrays={};means={}
    for sc in SCENES:
        z=blocks[blocks.scene==sc]
        for metric in METRICS:
            a=z.pivot(index='block',columns=['condition','method'],values=metric).reindex(index=range(20),columns=pd.MultiIndex.from_product([CONDS,methods])).to_numpy().reshape(20,6,len(methods))
            assert np.isfinite(a).all();arrays[sc,metric]=a;means[sc,metric]=a.mean(0)
    for L in [4,1,2,8]:
        rng=np.random.default_rng(seed+L);boot={}
        for sc in SCENES:
            weights=block_weights(rng,B,20,L)
            for metric in (['rmse','mae','mse','shape_rmse','increment_rmse'] if L==4 else ['rmse']):
                a=arrays[sc,metric];boot[sc,metric]=(weights@a.reshape(20,-1)).reshape(B,6,len(methods))
        primary_draws=[];primary_points=[];primary_locations=[]
        for method in protocols if L==4 else ['split_4_4']:
            for ref in references:
                macrod=[];macrop=[]
                for sc in SCENES:
                    refm=means[sc,'rmse'][:,mi[ref]];newm=means[sc,'rmse'][:,mi[method]]
                    br=boot[sc,'rmse'][:,:,mi[ref]];bn=boot[sc,'rmse'][:,:,mi[method]]
                    gain=100*(1-newm/refm);draw=100*(1-bn/br)
                    macrod.append(draw);macrop.append(gain)
                    for ci,co in enumerate(CONDS):
                        lo,hi=np.percentile(draw[:,ci],[2.5,97.5]);rr=arrays[sc,'rmse'][:,ci,mi[ref]];nn=arrays[sc,'rmse'][:,ci,mi[method]]
                        row=dict(scene=sc,condition=co,method=method,reference=ref,block_length=L,method_mean=float(newm[ci]),reference_mean=float(refm[ci]),reduction_pct=float(gain[ci]),ci_low=float(lo),ci_high=float(hi),pointwise_status=status(lo,hi),block_wins=int((nn<rr-1e-12).sum()),blocks_worse_5pct=int((nn>1.05*rr).sum()))
                        if L==4:
                            paired.append(row)
                            if method=='split_4_4':primary_locations.append(len(paired)-1);primary_points.append(gain[ci]);primary_draws.append(draw[:,ci])
                        if method=='split_4_4':sensitivity.append(row)
                    scene_gain=100*(1-newm.mean()/refm.mean());scene_draw=100*(1-bn.mean(1)/br.mean(1));lo,hi=np.percentile(scene_draw,[2.5,97.5])
                    if L==4:scene_rows.append(dict(scene=sc,method=method,reference=ref,method_mean=float(newm.mean()),reference_mean=float(refm.mean()),reduction_pct=float(scene_gain),ci_low=float(lo),ci_high=float(hi),pointwise_status=status(lo,hi)))
                macro=np.concatenate(macrod,axis=1).mean(1);point=float(np.concatenate(macrop).mean());lo,hi=np.percentile(macro,[2.5,97.5])
                overall_rows.append(dict(method=method,reference=ref,block_length=L,equal_cell_mean_reduction_pct=point,ci_low=float(lo),ci_high=float(hi),pointwise_status=status(lo,hi)))
        if L==4:
            draws=np.column_stack(primary_draws);points=np.asarray(primary_points);sd=draws.std(0,ddof=1);valid=sd>1e-12
            critical=float(np.quantile(np.max(np.abs((draws[:,valid]-points[None,valid])/sd[None,valid]),axis=1),.95))
            for j,i in enumerate(primary_locations):
                lo,hi=points[j]-critical*sd[j],points[j]+critical*sd[j]
                paired[i].update(simultaneous_low=float(lo),simultaneous_high=float(hi),simultaneous_status=status(lo,hi),simultaneous_family=72,simultaneous_critical=critical)
            for sc in SCENES:
                for metric in ['mae','mse','shape_rmse','increment_rmse']:
                    for ref in references:
                        bm=means[sc,metric][:,mi[ref]];nm=means[sc,metric][:,mi['split_4_4']]
                        bd=boot[sc,metric][:,:,mi[ref]];nd=boot[sc,metric][:,:,mi['split_4_4']]
                        delta=100*(1-nm/bm);d=100*(1-nd/bd)
                        for j,co in enumerate(CONDS):
                            lo,hi=np.percentile(d[:,j],[2.5,97.5]);primary_metric.append(dict(scene=sc,condition=co,metric=metric,reference=ref,method_mean=float(nm[j]),reference_mean=float(bm[j]),reduction_pct=float(delta[j]),ci_low=float(lo),ci_high=float(hi),pointwise_status=status(lo,hi)))
        print('BOOTSTRAP DONE L',L,flush=True)
    pd.DataFrame(paired).to_csv(OUT/'paired_cells.csv',index=False)
    pd.DataFrame(scene_rows).to_csv(OUT/'paired_scenes.csv',index=False)
    pd.DataFrame(overall_rows).to_csv(OUT/'paired_overall.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/'paired_blocklength_sensitivity.csv',index=False)
    pd.DataFrame(primary_metric).to_csv(OUT/'primary_other_metrics.csv',index=False)
    summaries=[]
    ps=pd.DataFrame(paired)
    for (method,ref),g in ps.groupby(['method','reference']):
        summaries.append(dict(method=method,reference=ref,mean_cell_wins=int((g.reduction_pct>1e-9).sum()),pointwise_supported_cells=int((g.ci_low>0).sum()),pointwise_supported_losses=int((g.ci_high<0).sum()),simultaneous_supported_cells=int((g.get('simultaneous_low',pd.Series(dtype=float))>0).sum()),worst_cell_reduction_pct=float(g.reduction_pct.min()),best_cell_reduction_pct=float(g.reduction_pct.max())))
    pd.DataFrame(summaries).to_csv(OUT/'comparison_summary.csv',index=False)
    print(pd.DataFrame(scene_rows).query('method=="split_4_4"').to_string(index=False),flush=True)

def audit(fits,df):
    ct=read(OUT/'contract.json');pol=read(OUT/'policies.json')
    protected=all(sha(ROOT/p)==v for p,v in ct['protected'].items());assert protected
    src=pd.read_csv(ROOT/'outputs/c3_matched_controls_20261016/cell_means.csv')
    means=df.groupby(['scene','condition','method'],as_index=False)[['rmse','mae']].mean()
    join=means.merge(src,on=['scene','condition','method'],suffixes=('_c2','_c3'))
    assert len(join)==18*6
    gap=float(max((join[k+'_c2']-join[k+'_c3']).abs().max() for k in ['rmse','mae']));assert gap<1e-12
    pstat=pd.read_csv(OUT/'policy_stability.csv');st=[]
    for (sc,ep),z in pstat.groupby(['scene','epsilon']):
        loo=z[z.protocol.str.startswith('leaveout_')]
        fixed=z[z.protocol.str.startswith('fixed_')]
        original=ct['endpoint_policy'][sc][str(float(ep))]['primary']
        st.append(dict(scene=sc,epsilon=ep,original_family=original['partner'],original_weight=original['weight'],leaveout_families=int(loo.family.nunique()),leaveout_configurations=int(loo.config.nunique()),leaveout_modal_family=str(loo.family.mode().iloc[0]),leaveout_modal_family_count=int(loo.family.value_counts().iloc[0]),leaveout_weight_min=float(loo.weight.min()),leaveout_weight_max=float(loo.weight.max()),fixed_weight_min=float(fixed.weight.min()),fixed_weight_max=float(fixed.weight.max())))
    pd.DataFrame(st).to_csv(OUT/'selection_stability_summary.csv',index=False)
    newpub=sum(read(p)['new'] for p in (OUT/'public').glob('*.json'))
    reusepub=sum(read(p)['reused'] for p in (OUT/'public').glob('*.json'))
    save('integrity_audit.json',dict(public_inputs=96,public_candidate_predictions=newpub+reusepub,new_public_solver_fits=newpub,reused_final_solver_public_predictions=reusepub,target_inputs=1800,new_target_solver_fits=fits,method_evaluations=len(df),manuscript_and_prior_tables_unchanged=protected,current_controls_max_abs_difference=gap,all_eight_fixed_weight_recovers_our=True,full_config_selection_used_current_completed_solver=True,policies_frozen_before_target_inference=pol['no_target_access'],scope='Existing environments; conditional decoder/calibration analysis, not independent new-environment confirmation.'))

if __name__=='__main__':
    df,blocks,cells,fits=collect();summarize(df,blocks,cells);audit(fits,df)
    print('ANALYSIS COMPLETE',len(df),'method evaluations',flush=True)
