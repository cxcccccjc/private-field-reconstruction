"""Matched follow-up analysis; development evidence is kept separate by scope."""
from runtime import *
import math
sp=importlib.util.spec_from_file_location('reencode_analysis_runtime',Path(__file__).with_name('reencode.py'))
re=importlib.util.module_from_spec(sp);sp.loader.exec_module(re)
dest=OUT/'analysis';old=pd.read_csv(dest/'all_metrics.csv');old['scope']='regression';h=pd.read_csv(dest/'holdout_all_metrics.csv');h['scope']='temporal';h['condition']='eps'+h.eps.astype(int).astype(str)
base=pd.concat([old,h],ignore_index=True)
mapping={'our-fallback':'our-completed','GLS-fallback':'GLS','Scalar-D10-fallback':'Scalar-D10','TIME-DMF-fallback':'TIME-DMF','TTDI-fallback':'TTDI','PCKV-GRR-fallback':'PCKV-GRR+public-prior','Base-fallback':'Base','Auxiliary-fallback':'our-completed-auxiliary'}
rows=[]
for name,prev in mapping.items():
    part=base[base.method==prev].copy();part['method']=name;rows.append(part)
full=pd.concat(rows,ignore_index=True);flagged=[];saturation=[]
for job in read(re.DEST/'contract.json')['target_jobs']:
    ca=job['case'];tag=job['folder']+'_'+r.label(ca);z=read(re.DEST/f'target/{tag}.json');scope='regression' if job['folder']=='fresh' else 'temporal'
    mask=(full.scope==scope)&(full.phase==job['phase'])&(full.dataset==ca[0])&(full.predictor==ca[1])&(full['repeat']==ca[2])&(full.block==ca[3])&(full.eps==ca[4])
    for new,oldname in mapping.items():
        nm={'our-fallback':'our-fallback','GLS-fallback':'GLS','Scalar-D10-fallback':'Scalar-D10','TIME-DMF-fallback':'TIME-DMF','TTDI-fallback':'TTDI','PCKV-GRR-fallback':'PCKV-GRR+public-prior','Base-fallback':'Base','Auxiliary-fallback':'selected auxiliary'}[new]
        ix=mask&(full.method==new)
        if new=='PCKV-GRR-fallback':assert ix.sum()==1
        else:assert ix.sum()==1,(job,new,ix.sum())
        for metric,value in z['metrics'][nm].items():full.loc[ix,metric]=value
        flagged.append(dict(scope=scope,phase=job['phase'],dataset=ca[0],predictor=ca[1],repeat=ca[2],block=ca[3],eps=ca[4],method=new,**z['metrics'][nm]))
    dd,pk,y,rec,w,cs,fs=re.inputs(ca,'target',job)
    opk=get_target('fresh',ca)[0] if job['folder']=='fresh' else packet(OUT/f'holdout/packets/{job["old_tag"]}.npz')
    rates=[]
    for ctx in [opk,pk]:
        hit=0;active=0
        for c0,t in np.ndindex(ctx['mu'].shape[:2]):
            aa=rec['A'][c0,t];center=np.interp(rec['u'][c0,t],m.GRID,ctx['mu'][c0,t]);hit+=int(((abs(rec['y'][c0,t]-center)>ctx['rad'][c0,t,0])&aa).sum());active+=int(aa.sum())
        rates.append(hit/max(1,active))
    saturation.append(dict(scope=scope,dataset=ca[0],eps=ca[4],predictor=ca[1],repeat=ca[2],block=ca[3],old_active_event_saturation=rates[0],new_active_event_saturation=rates[1],radius_ratio=float(np.mean(pk['rad']/opk['rad']))))
full.to_csv(dest/'reencoded_full_cases.csv',index=False);pd.DataFrame(flagged).to_csv(dest/'reencoded_affected_cases.csv',index=False);pd.DataFrame(saturation).to_csv(dest/'reencoded_saturation.csv',index=False)
metrics_=['rmse','mae','mse','physical_rmse','shape_rmse','increment_rmse'];keys=['scope','phase','dataset','eps','condition','method']
means=full.groupby(keys,as_index=False)[metrics_].mean();means.to_csv(dest/'reencoded_full_means.csv',index=False)
affected=pd.DataFrame(flagged).groupby(['scope','dataset','eps','method'],as_index=False)[metrics_].mean();affected.to_csv(dest/'reencoded_affected_means.csv',index=False)
print(means[means.dataset.isin(['indoor_co2','outdoor_temperature'])].pivot(index=['scope','dataset','eps'],columns='method',values='rmse').round(6).to_string())
print('AFFECTED',affected.pivot(index=['scope','dataset','eps'],columns='method',values='rmse').round(6).to_string())

# Every public and target run must have completed with an exact old-count replay.
contract=read(re.DEST/'contract.json')
assert contract['code_sha']==sha(Path(__file__).with_name('reencode.py'))
public_records=[read(re.DEST/f'public/{r.label(ca)}.json') for ca in contract['public_cases']]
target_records=[read(re.DEST/f'target/{job["folder"]}_{r.label(job["case"])}.json') for job in contract['target_jobs']]
assert len(public_records)==96 and len(target_records)==20
assert all(z['old_counts_reproduced'] for z in public_records+target_records)
for path in re.DEST.glob('*_worker_*.json'):
    record=read(path);assert record['complete'] and not record['errors']
assert len(list(re.DEST.glob('public_worker_*.json')))==12
assert len(list(re.DEST.glob('target_worker_*.json')))==4
assert len(full[full.method=='our-fallback'])==3200 and not full[metrics_].isna().any().any()

# Unchanged branches are inherited, not newly fitted; inspect every one.
idcols=['scope','phase','dataset','eps','condition','predictor','repeat','block']
changed=pd.DataFrame(flagged)[idcols[:4]+['predictor','repeat','block']].drop_duplicates()
assert len(changed)==20
changes=[]
for name,prev in mapping.items():
    a=full[full.method==name];b=base[base.method==prev]
    pair=a.merge(b,on=idcols,suffixes=('_new','_old'),validate='one_to_one')
    pair=pair.merge(changed.assign(flagged=True),on=list(changed.columns),how='left')
    healthy=pair[pair.flagged.isna()]
    maximum=float(np.max(abs(healthy.rmse_new-healthy.rmse_old)))
    assert maximum==0
    changes.append(dict(method=name,available_cases=len(a),unchanged_cases=len(healthy),max_unflagged_difference=maximum))
pd.DataFrame(changes).to_csv(dest/'reencoded_noninterference.csv',index=False)

# Retain observed stages and the equal-trigger simple fallback as controls.
gg=[]
for scope,fn in [('regression','guard_regression_cases.csv'),('temporal','guard_holdout_cases.csv')]:
    g=pd.read_csv(dest/fn);g=g[g.method.isin(['our-guarded','Guard-to-persistence'])].copy();g['scope']=scope
    if scope=='temporal':g['condition']='eps'+g.eps.astype(int).astype(str)
    gg.append(g)
compare=pd.concat([full,base[base.method.isin(['our-anchor','our-completed','Public persistence'])],*gg],ignore_index=True)
assert not compare.duplicated(idcols+['method']).any()
compare.to_csv(dest/'final_stage_cases.csv',index=False)
compare.groupby(keys,as_index=False)[metrics_].mean().to_csv(dest/'final_stage_means.csv',index=False)
blocks=compare.groupby(keys+['block'],as_index=False)[metrics_].mean()
blocks.to_csv(dest/'reencoded_block_metrics.csv',index=False)
sp=importlib.util.spec_from_file_location('paired_analysis',Path(__file__).with_name('analyze.py'))
pa=importlib.util.module_from_spec(sp);sp.loader.exec_module(pa)
rng=np.random.default_rng(2026101601);pairs=[];tails=[];components=[]
references=['our-anchor','our-completed','our-guarded','Guard-to-persistence','GLS-fallback','Scalar-D10-fallback','TIME-DMF-fallback','TTDI-fallback','PCKV-GRR-fallback','Base-fallback','Auxiliary-fallback','Public persistence']
for key,sub in blocks.groupby(keys[:-1]):
    pivot=sub.pivot(index='block',columns='method',values='rmse').sort_index()
    for ref in references:
        if ref not in pivot:continue
        joint=pivot[['our-fallback',ref]].dropna();a=joint['our-fallback'].to_numpy();b=joint[ref].to_numpy()
        ci=pa.paired_ci(a,b,rng)
        pairs.append(dict(zip(keys[:-1],key),reference=ref,blocks=len(a),improvement_pct=100*(1-a.mean()/b.mean()),ci_low=ci[0],ci_high=ci[1],wins=int((a<b).sum()),note='Exploratory paired adjacent-block interval after development on exposed outcomes; no confirmatory or future-success interpretation'))
        for metric in ['rmse','mse','shape_rmse','increment_rmse']:
            vals=sub.groupby('method')[metric].mean();av=float(vals['our-fallback']);bv=float(vals[ref])
            components.append(dict(zip(keys[:-1],key),reference=ref,metric=metric,our=av,control=bv,improvement_pct=100*(1-av/max(bv,1e-15))))
for key,sub in blocks.groupby(keys):
    values=sub.rmse.to_numpy();nt=max(1,math.ceil(.1*len(values)))
    tails.append(dict(zip(keys,key),blocks=len(values),mean=float(values.mean()),worst_block=float(values.max()),tail10=float(np.sort(values)[-nt:].mean())))
pd.DataFrame(pairs).to_csv(dest/'reencoded_paired.csv',index=False)
pd.DataFrame(tails).to_csv(dest/'reencoded_tail.csv',index=False)
pd.DataFrame(components).to_csv(dest/'reencoded_components.csv',index=False)
save(dest/'reencoding_summary.json',dict(total_conditional_inputs=3200,newly_encoded=20,unchanged=3180,public_fallback_cases=96,role='Follow-up development after both earlier evaluations were inspected; no new independent confirmation.',all_old_counts_reproduced=True,old_count_replay_checks=116,full_candidates=list(mapping),coverage=changes,scope_caution='Author-network conditional rows cover 1400 external/fresh/temporal inputs; original primary-table author rows remain in separate unchanged files.'))
