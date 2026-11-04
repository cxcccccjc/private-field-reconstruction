from core import *
import argparse
MS=['rmse','mae','mse','p95','maximum','shape_rmse','increment_rmse','physical_rmse']

def summarize(phase):
    folder=OUT/phase if phase!='fresh' else OUT/'fresh/external'
    src=folder/('target_results' if phase=='fresh' else 'target')
    files=sorted(src.glob('*.json'));expected={'original':1800,'external':480,'fresh':464}[phase]
    assert len(files)==expected,(len(files),expected)
    numerics=OUT/f'{phase}/solver_control/target'
    have_numerics=len(list(numerics.glob('*.json')))==expected
    rows=[];coverage=[];diagnostics=[]
    for path in files:
        z=read(path);ca=z['case']
        if phase=='original':key,se,b,cond=ca;ep=float(z['eps']);rep=0
        else:key,se,rep,b,ep=ca;cond=int(ep)
        meta=dict(dataset=key,predictor=se,repetition=rep,block=b,condition=cond,eps=ep)
        for name,v in z['metrics'].items():rows.append(dict(meta,method=name,**v))
        if have_numerics:
            control=read(numerics/path.name)
            rows.append(dict(meta,method='Numerics-only',**control['metrics']))
        if phase in ['external','fresh']:
            extra=read((OLD/'external' if phase=='external' else folder)/'gls_reselected'/path.name)
            rows.append(dict(meta,method='GLS-refit',**extra['metrics']))
        if phase=='fresh':
            inp=packet(folder/'target_packets'/path.with_suffix('.npz').name);pred=packet(path.with_suffix('.npz'))
            lo,hi,_,_=envelope(inp);y=pred['truth'];inside=(y>=lo)&(y<=hi)
            ev=dict(nodes=int(y.size),covered=int(inside.sum()),base_outside=int(((pred['Base']<lo)|(pred['Base']>hi)).sum()),
                old_outside=int(((pred['our-002']<lo)|(pred['our-002']>hi)).sum()),new_outside=int(((pred['our']<lo)|(pred['our']>hi)).sum()))
        else:ev=z['envelope']
        coverage.append(dict(meta,**ev))
        diag=z['diagnostics']['repair']['our'] if phase=='fresh' else z['diagnostics']['our']
        windows=diag.get('windows',[])
        diagnostics.append(dict(meta,seconds=diag['seconds'],windows=len(windows),
            unanchored_windows=sum(v['completion']['nullity']>0 for v in windows),
            public_start_windows=sum(v['origin']=='public_start' for v in windows),
            reported_optimizer_errors=sum(len(v['optimizer_errors']) for v in windows),
            max_stationarity_gap=max((v['stationarity_gap'] or 0 for v in windows),default=0)))
    dest=folder/'analysis';dest.mkdir(exist_ok=True);df=pd.DataFrame(rows)
    df.to_csv(dest/'case_metrics.csv',index=False)
    group=['dataset','condition','eps','block','method'];block=df.groupby(group,as_index=False)[MS].mean()
    sizes=df.groupby(group).size();assert set(sizes)=={5 if phase=='original' else 4}
    block.to_csv(dest/'episode_metrics.csv',index=False)
    mean=block.groupby(['dataset','condition','eps','method'],as_index=False)[MS].mean()
    mean.to_csv(dest/'cell_means.csv',index=False)
    for metric in MS:mean.pivot(index='method',columns=['dataset','condition'],values=metric).to_csv(dest/f'{metric}_table.csv')
    pd.DataFrame(coverage).to_csv(dest/'envelope_coverage.csv',index=False)
    cov=pd.DataFrame(coverage).groupby(['dataset','condition','eps'],as_index=False)[['nodes','covered','base_outside','old_outside','new_outside']].sum()
    cov['coverage_pct']=100*cov.covered/cov.nodes;cov.to_csv(dest/'coverage_summary.csv',index=False)
    dg=pd.DataFrame(diagnostics);dg.to_csv(dest/'solver_diagnostics.csv',index=False)
    tails=df.groupby(['dataset','condition','eps','method'],as_index=False).agg(worst_episode=('rmse','max'),
        worst_node=('maximum','max'),p99_episode=('rmse',lambda v:np.quantile(v,.99)),mean_episode=('rmse','mean'))
    tails.to_csv(dest/'tails.csv',index=False)
    if phase=='original':
        old=pd.read_csv(r.PRIMARY/'analysis/combined_primary_metrics.csv')
        old=old.rename(columns={'scene':'dataset','world':'condition'})
        baseline=old[old.method=='our'].groupby(['dataset','condition'])[['rmse','mae']].mean().sort_index()
        replay=mean[mean.method=='Base'].set_index(['dataset','condition'])[['rmse','mae']].sort_index()
        assert np.max(abs(baseline.to_numpy()-replay.to_numpy()))<1e-12
        old=old[old.method!='our']
        legacy=old.groupby(['dataset','condition','method'],as_index=False)[['rmse','mae']].mean()
        combined=pd.concat([legacy,mean[mean.method.isin(['our','our-002','Base'])][['dataset','condition','method','rmse','mae']]],ignore_index=True)
        combined.to_csv(dest/'full_main_literature_means.csv',index=False)
    bootstrap(block,dest)
    print(phase,mean[mean.method.isin(['Base','our-002','our','Anchor-only','Envelope-only','Postclip-only'])].pivot(index='method',columns=['dataset','condition'],values='rmse').round(6).to_string())

def bootstrap(block,dest):
    rng=np.random.default_rng(2026101531);B=20000;keys=sorted(block.dataset.unique());effects=[];macros=[]
    refs=[name for name in ['Base','our-002','Postclip-only','Anchor-only','Envelope-only','Numerics-only','GLS-refit','GLS-refined','Scalar-D10','Scalar-D6'] if name in block.method.unique()]
    for L in [1,2,4,8]:
        draws={}
        for key in keys:
            n=block[block.dataset==key].block.nunique();starts=rng.integers(0,n,size=(B,int(np.ceil(n/L))))
            draws[key]=((starts[:,:,None]+np.arange(L)[None,None,:])%n).reshape(B,-1)[:,:n]
        for metric in ['rmse','mae','mse']:
            for ref in refs:
                samples=[];points=[]
                for (key,cond),g in block.groupby(['dataset','condition']):
                    a=g.pivot(index='block',columns='method',values=metric).sort_index();our=a['our'].to_numpy();v=a[ref].to_numpy()
                    gain=100*(1-our[draws[key]].mean(1)/v[draws[key]].mean(1));point=100*(1-our.mean()/v.mean())
                    lo,hi=np.quantile(gain,[.025,.975]);samples.append(gain);points.append(point)
                    effects.append(dict(dataset=key,condition=cond,metric=metric,reference=ref,block_length=L,episodes=len(a),
                        point_pct=point,lower_pct=lo,upper_pct=hi,bootstrap_positive_fraction=float(np.mean(gain>0))))
                sample=np.mean(samples,axis=0);lo,hi=np.quantile(sample,[.025,.975])
                macros.append(dict(metric=metric,reference=ref,block_length=L,cells=len(samples),point_pct=np.mean(points),
                    lower_pct=lo,upper_pct=hi,bootstrap_positive_fraction=float(np.mean(sample>0))))
    pd.DataFrame(effects).to_csv(dest/'paired_intervals.csv',index=False);pd.DataFrame(macros).to_csv(dest/'macro_intervals.csv',index=False)
    print(pd.DataFrame(macros).query('block_length==4 and metric=="rmse"').to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase');a=ap.parse_args();summarize(a.phase)
