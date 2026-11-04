"""Aggregate only completed measured runs; keep temporal blocks as inference units."""
from completion_env import *
import argparse,math
A=OUT/'analysis';A.mkdir(exist_ok=True)
METRICS=['rmse','mae','mse','shape_rmse','increment_rmse']
def write(name,df):
    df.to_csv(A/(name+'.csv'),index=False,float_format='%.12g')
def condition(j):
    z=j.get('metadata',{})
    if j['suite']!='supplement':return j['condition']
    f=z['family']
    if f=='cap':return f"{j['condition']};cap={z['server_cap']}"
    if f=='causal':return f"T={z['T']};world={z['world']}"
    if f=='participation':return f"rho={z['rho']}"
    if f=='budget':return f"epsilon={j['eps']}"
    return j['condition']
def rowmeta(j):
    return dict(suite=j['suite'],family=j.get('metadata',{}).get('family',j['suite']),id=j['id'],scene=j['scene'],eps=j['eps'],condition=condition(j),block=j['block'],predictor=j['predictor'],repeat=j['repeat'])
def block_summary(df,keys,name):
    mm=[m for m in METRICS if m in df]
    means=df.groupby(keys+['method'],dropna=False)[mm].mean().reset_index()
    counts=df.groupby(keys+['method'],dropna=False).size().rename('runs').reset_index()
    means=means.merge(counts,on=keys+['method']);write(name+'_means',means)
    bb=df.groupby(keys+['block','method'],dropna=False)[mm].mean().reset_index();write(name+'_blocks',bb)
    tails=[]
    for vals,z in bb.groupby(keys+['method'],dropna=False):
        if not isinstance(vals,tuple):vals=(vals,)
        v=z.rmse.to_numpy();k=max(1,int(math.ceil(len(v)*.1)))
        tails.append(dict(zip(keys+['method'],vals),blocks=len(v),worst_block=float(v.max()),tail10=float(np.sort(v)[-k:].mean()),pooled_rmse=float(np.sqrt(z.mse.mean()))))
    write(name+'_tails',pd.DataFrame(tails));return means,bb
def paired(bb,keys,name,comparators=None):
    rows=[];rng=np.random.default_rng(2026101611)
    for vals,z in bb.groupby(keys,dropna=False):
        if not isinstance(vals,tuple):vals=(vals,)
        meta=dict(zip(keys,vals));methods=[x for x in z.method.unique() if x!='our' and (comparators is None or x in comparators)]
        for metric in METRICS:
            pv=z.pivot(index='block',columns='method',values=metric)
            if 'our' not in pv:continue
            for method in methods:
                pair=pv[['our',method]].dropna().sort_index();n=len(pair)
                if n<2:continue
                x=pair['our'].to_numpy();y=pair[method].to_numpy();L=min(4,max(1,n//3));starts=rng.integers(0,n,size=(4000,math.ceil(n/L)))
                ix=((starts[:,:,None]+np.arange(L))%n).reshape(4000,-1)[:,:n];diff=(x-y)[ix].mean(1)
                lo,hi=np.quantile(diff,[.025,.975])
                rows.append(dict(**meta,metric=metric,comparator=method,blocks=n,block_span=L,our=float(x.mean()),baseline=float(y.mean()),
                    delta=float((x-y).mean()),reduction_pct=float(100*(1-x.mean()/y.mean())) if y.mean() else None,
                    interval_lower=float(lo),interval_upper=float(hi),fraction_blocks_better=float(np.mean(x<y)),
                    interval_scope='Conditional moving-block resampling; not independent-environment confirmation'))
    write(name+'_paired',pd.DataFrame(rows));return rows
def replay():
    ct=read(OUT/'replay_contract.json');rows=[];inventory=[]
    for j in ct['jobs']:
        path=OUT/f"replay/{j['suite']}/{j['id']}.json";z=read(path);meta=rowmeta(j)
        for method,met in z['metrics'].items():rows.append(dict(**meta,method=method,**met))
        inventory.append(dict(**meta,packet=j['packet'],prediction=str(path.with_suffix('.npz').relative_to(ROOT)),seconds=z['seconds']))
    df=pd.DataFrame(rows);write('replay_runs',df);write('input_inventory',pd.DataFrame(inventory))
    keys=['suite','family','scene','eps','condition'];means,bb=block_summary(df,keys,'replay')
    paired(bb,keys,'replay',['Base','GLS','Scalar-D10','archived-002','Public forecast'])
    overall=df[df.method.isin(['our','Base','archived-002'])].groupby(['suite','method'])[METRICS].mean().reset_index();write('replay_overall',overall)
    native=df[df.suite=='native'].copy();more=[]
    for j in ct['jobs']:
        if j['suite']!='native':continue
        z=read(OUT/f"native_controls/{j['id']}.json");meta=rowmeta(j)
        for method,met in z['metrics'].items():
            if method!='Public forecast':more.append(dict(**meta,method=method,**met))
    native=pd.concat([native,pd.DataFrame(more)],ignore_index=True);write('native_runs',native)
    _,nb=block_summary(native,['scene','eps'],'native');paired(nb,['scene','eps'],'native')
    cct=read(OUT/'components/contract.json');com=[]
    for ca in cct['test_cases']:
        sc,se,b,wi,variant=ca;z=read(OUT/f'components/target/{r.label(ca)}.json')
        com.append(dict(scene=sc,eps=z['eps'],block=b,predictor=se,world=wi,method=variant,**z['metrics']['our']))
    cf=pd.DataFrame(com)
    for sc,se,b,wi in sorted(set(tuple(ca[:-1]) for ca in cct['test_cases'])):
        tag=f'{sc}_{se}_0_{b}_{wi}';z=read(OUT/f'replay/confirmation/{tag}.json')
        for method in ['our','Base','Auxiliary']:
            com.append(dict(scene=sc,eps=z['job']['eps'],block=b,predictor=se,world=wi,method=method,**z['metrics'][method]))
    cf=pd.DataFrame(com);write('component_runs',cf);_,cb=block_summary(cf,['scene','eps'],'components');paired(cb,['scene','eps'],'components')
    save(A/'replay_summary.json',dict(inputs=len(ct['jobs']),gate_fired=len(ct['tripped_inputs']),native_inputs=120,component_targets=len(cct['test_cases']),source_archive_unchanged=fingerprint(rt.PAPER)==ct['preserved'],source='All registered inputs, no outcome selection'))
    print(overall.to_string(index=False),flush=True)
def channels():
    import channel_validation as ch
    rows=[];sat=[]
    for ca in ch.targets():
        path=OUT/f'channels/target/{r.label(ca)}.json';z=read(path);key,se,rep,b,ep=ca
        meta=dict(source=key,scene=ch.SOURCES[key]['scene'],eps=ep,block=b,predictor=se,repeat=rep)
        for method,met in z['metrics'].items():rows.append(dict(**meta,method=method,**met))
        sat.append(dict(**meta,saturation=z['saturation'],gate_fired=z['gate_fired'],mode=z['mode']))
    df=pd.DataFrame(rows);write('channel_runs',df);write('channel_saturation',pd.DataFrame(sat));_,bb=block_summary(df,['source','eps'],'channels');paired(bb,['source','eps'],'channels')
def stress():
    ct=read(OUT/'forecast_stress/contract.json');rows=[];sat=[]
    for ca in ct['jobs']:
        z=read(OUT/f'forecast_stress/target/{r.label(ca)}.json');sc,se,rep,b,ep,co=ca
        meta=dict(scene=sc,eps=ep,block=b,condition=co)
        for method,met in z['metrics'].items():rows.append(dict(**meta,method=method,**met))
        sat.append(dict(**meta,**{k:z[k] for k in ['sites','triggered_sites','old_saturation','new_saturation','evaluation_only_forecast_rmse','synthetic_reference']}))
    df=pd.DataFrame(rows);write('stress_runs',df);write('stress_saturation',pd.DataFrame(sat));_,bb=block_summary(df,['scene','eps','condition'],'stress');paired(bb,['scene','eps','condition'],'stress')
def adaptive():
    ct=read(OUT/'adaptive/contract.json');rows=[];trace=[]
    for ca in ct['cases']:
        z=read(OUT/f'adaptive/target/{r.label(ca)}.json');sc,se,b,wi=ca
        for direction,ms in z['metrics'].items():
            for method,met in ms.items():rows.append(dict(scene=sc,eps=z['eps'],block=b,predictor=se,direction=direction,method=method,**met))
            t=z['traces'][direction];trace.append(dict(scene=sc,eps=z['eps'],block=b,predictor=se,direction=direction,calls=t['calls'],seconds=t['seconds']))
    df=pd.DataFrame(rows);write('adaptive_runs',df);write('adaptive_search',pd.DataFrame(trace));_,bb=block_summary(df,['scene','eps','direction'],'adaptive');paired(bb,['scene','eps','direction'],'adaptive')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['replay','channels','stress','adaptive','all']);a=ap.parse_args()
    for name in (['replay','channels','stress','adaptive'] if a.phase=='all' else [a.phase]):globals()[name]()
