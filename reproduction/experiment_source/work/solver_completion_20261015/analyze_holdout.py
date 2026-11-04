from runtime import *
import importlib.util
sp=importlib.util.spec_from_file_location('solver_analysis',Path(__file__).with_name('analyze.py'))
an=importlib.util.module_from_spec(sp);sp.loader.exec_module(an)
ct=read(OUT/'holdout/contract.json');rows=[]
for ca in ct['jobs']:
    v=read(OUT/f'holdout/target/{r.label(ca)}.json');ph,key,se,rep,b,ep=ca
    for method,mm in v['metrics'].items():rows.append(dict(phase=ph,dataset=key,predictor=se,repeat=rep,block=b,start=v['start'],eps=ep,method=method,**mm))
    pk=packet(OUT/f'holdout/packets/{r.label(ca)}.npz');preds=packet(OUT/f'holdout/target/{r.label(ca)}.npz')
    for method,mm in an.simple.references(ph,key,v['start'],pk,preds['truth']).items():rows.append(dict(phase=ph,dataset=key,predictor=se,repeat=rep,block=b,start=v['start'],eps=ep,method=method,**mm))
df=pd.DataFrame(rows);dest=OUT/'analysis';dest.mkdir(exist_ok=True)
df.to_csv(dest/'holdout_all_metrics.csv',index=False)
metrics_=['rmse','mae','mse','physical_rmse','shape_rmse','increment_rmse'];keys=['dataset','eps','method']
means=df.groupby(keys,as_index=False)[metrics_].mean();means.to_csv(dest/'holdout_cell_summary.csv',index=False)
block=df.groupby(keys+['block'],as_index=False)[metrics_].mean();block.to_csv(dest/'holdout_block_metrics.csv',index=False)
rng=np.random.default_rng(202610151);comp=[]
for (key,ep),part in block.groupby(['dataset','eps']):
    pvt=part.pivot(index='block',columns='method',values='rmse').sort_index()
    for our in ['our-completed','our-reselected']:
        for ref in ['Base','our-anchor','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+public-prior']:
            a=pvt[our].to_numpy();b=pvt[ref].to_numpy();ci=an.paired_ci(a,b,rng)
            comp.append(dict(dataset=key,eps=ep,method=our,reference=ref,blocks=len(a),improvement_pct=100*(1-a.mean()/b.mean()),ci_low=ci[0],ci_high=ci[1],wins=int((a<b).sum()),interpretation='Conditional moving-block interval on newly evaluated times in previously used sources; no familywise significance or future-success probability claim'))
pd.DataFrame(comp).to_csv(dest/'holdout_paired.csv',index=False)
summary=dict(cases=len(ct['jobs']),physical_sources=3,temporal_blocks=sum(len(z['starts']) for z in ct['sources'].values()),
    role='Prospective disjoint-time replication on used sources; not new-source independence; no new CO2 or air-pollution episodes available under this partition.',
    all_predictions_finite=bool(np.isfinite(df.rmse).all()),policy_sha=sha(OUT/'policies.json'))
save(dest/'holdout_summary.json',summary);print(json.dumps(summary));print(means.pivot(index=['dataset','eps'],columns='method',values='rmse').round(5).to_string())
