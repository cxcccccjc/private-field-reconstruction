from supplement_runtime import *
import argparse

def summarize(phase):
    folder=OUT/('old_gls' if phase=='old_gls' else 'external')
    source=folder/('results' if phase=='old_gls' else 'target_results')
    files=sorted(source.glob('*.json'));assert len(files)==480,(phase,len(files))
    rows=[];diagnostics=[]
    for path in files:
        z=read(path)
        if phase=='old_gls':
            key,se,rep,b,wi=z['case'];eps=float(z['eps']);di=z['diagnostic']
        else:
            key,se,rep,b,eps=z['case'];di=z['diagnostics']['GLS-refined']
        for name,v in z['metrics'].items():rows.append(dict(dataset=key,predictor=se,repetition=rep,block=b,eps=eps,method=name,**v))
        if phase=='external':
            extra=read(folder/'gls_reselected'/path.name)
            rows.append(dict(dataset=key,predictor=se,repetition=rep,block=b,eps=eps,method='GLS-refit',**extra['metrics']))
        attempts=di['attempts']
        diagnostics.append(dict(dataset=key,eps=eps,block=b,predictor=se,repetition=rep,
            original_objective=di['original_objective'],refined_objective=di['refined_objective'],objective_decrease=di['objective_decrease'],
            original_gradient=di['original_projected_gradient'],refined_gradient=di['refined_projected_gradient'],
            old_seconds=di['old_seconds'],refine_seconds=di['refinement_seconds'],
            successful_starts=sum(x['success'] for x in attempts),starts=len(attempts),iterations=sum(x['iterations'] for x in attempts),
            original_replay_max_difference=z.get('original_replay_max_difference',np.nan)))
    analysis=folder/'analysis';analysis.mkdir(exist_ok=True)
    df=pd.DataFrame(rows);df.to_csv(analysis/'case_metrics.csv',index=False)
    ms=[x for x in ['rmse','mae','mse','p95','maximum','shape_rmse','increment_rmse','physical_rmse'] if x in df]
    block=df.groupby(['dataset','eps','block','method'],as_index=False)[ms].mean()
    counts=df.groupby(['dataset','eps','block','method']).size();assert set(counts)=={4}
    block.to_csv(analysis/'episode_metrics.csv',index=False)
    mean=block.groupby(['dataset','eps','method'],as_index=False)[ms].mean()
    mean.to_csv(analysis/'cell_means.csv',index=False)
    for metric in ms:
        mean.pivot(index='method',columns=['dataset','eps'],values=metric).to_csv(analysis/f'{metric}_table.csv')
    comparisons=[]
    for (key,ep),a in mean.groupby(['dataset','eps']):
        a=a.set_index('method');ours=a.loc['our']
        for name,z in a.iterrows():
            if name=='our':continue
            comparisons.append(dict(dataset=key,eps=ep,reference=name,**{k+'_reduction_pct':float(100*(1-ours[k]/z[k])) for k in ms}))
    pd.DataFrame(comparisons).to_csv(analysis/'relative_effects.csv',index=False)
    wins=[]
    for (key,ep),part in block.groupby(['dataset','eps']):
        a=part.pivot(index='block',columns='method',values='rmse')
        for ref in a.columns:
            if ref!='our':wins.append(dict(dataset=key,eps=ep,reference=ref,episodes=len(a),
                episodes_lower_nrmse=int((a['our']<a[ref]).sum()),episodes_equal_nrmse=int((a['our']==a[ref]).sum())))
    pd.DataFrame(wins).to_csv(analysis/'episode_wins.csv',index=False)
    diag=pd.DataFrame(diagnostics);diag.to_csv(analysis/'gls_diagnostics.csv',index=False)
    dm=diag.groupby(['dataset','eps'],as_index=False).agg(cases=('block','size'),
        original_objective=('original_objective','mean'),refined_objective=('refined_objective','mean'),
        objective_decrease_mean=('objective_decrease','mean'),objective_decrease_max=('objective_decrease','max'),
        old_gradient_median=('original_gradient','median'),refined_gradient_median=('refined_gradient','median'),
        old_seconds_median=('old_seconds','median'),refine_seconds_median=('refine_seconds','median'),
        successful_starts=('successful_starts','sum'),starts=('starts','sum'),
        replay_max=('original_replay_max_difference','max'))
    dm.to_csv(analysis/'gls_summary.csv',index=False)
    bootstrap(block,analysis)
    print(phase,'NRMSE');print(mean.pivot(index='method',columns=['dataset','eps'],values='rmse').round(5).to_string())
    print('GLS diagnostics');print(dm.to_string(index=False))

def bootstrap(block,analysis):
    rng=np.random.default_rng(2026101519);allmethods=sorted(block.method.unique());keys=sorted(block.dataset.unique())
    effects=[];macro=[];domains=[];B=20000
    for length in [1,2,4,8]:
        draws={}
        for key in keys:
            n=int(block[block.dataset==key].block.nunique());starts=rng.integers(0,n,size=(B,int(np.ceil(n/length))))
            draws[key]=((starts[:,:,None]+np.arange(length)[None,None,:])%n).reshape(B,-1)[:,:n]
        for metric in ['rmse','mae','mse']:
            store={name:[] for name in allmethods if name!='our'};points={name:[] for name in store}
            for (key,ep),g in block.groupby(['dataset','eps']):
                a=g.pivot(index='block',columns='method',values=metric).sort_index();assert not a.isna().any().any()
                our=a['our'].to_numpy();bm=our[draws[key]].mean(1)
                for name in store:
                    ref=a[name].to_numpy();gain=100*(1-bm/ref[draws[key]].mean(1));point=float(100*(1-our.mean()/ref.mean()))
                    lo,hi=np.quantile(gain,[.025,.975]);store[name].append(gain);points[name].append(point)
                    effects.append(dict(dataset=key,eps=ep,metric=metric,reference=name,block_length=length,n=len(a),
                        point_pct=point,lower_pct=lo,upper_pct=hi,bootstrap_positive_fraction=float(np.mean(gain>0))))
            for name,v in store.items():
                gain=np.mean(v,axis=0);lo,hi=np.quantile(gain,[.025,.975])
                macro.append(dict(metric=metric,reference=name,block_length=length,cells=len(v),point_pct=float(np.mean(points[name])),
                    lower_pct=lo,upper_pct=hi,bootstrap_positive_fraction=float(np.mean(gain>0))))
                # groupby above orders datasets then budgets, matching sorted keys.
                for i,key in enumerate(keys):
                    sample=np.mean(v[2*i:2*i+2],axis=0);low,high=np.quantile(sample,[.025,.975])
                    domains.append(dict(dataset=key,metric=metric,reference=name,block_length=length,
                        point_pct=float(np.mean(points[name][2*i:2*i+2])),lower_pct=low,upper_pct=high,
                        bootstrap_positive_fraction=float(np.mean(sample>0))))
    pd.DataFrame(effects).to_csv(analysis/'paired_intervals.csv',index=False)
    pd.DataFrame(macro).to_csv(analysis/'macro_intervals.csv',index=False)
    pd.DataFrame(domains).to_csv(analysis/'domain_intervals.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['old_gls','external']);a=ap.parse_args();summarize(a.phase)
