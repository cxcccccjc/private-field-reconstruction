from followup_common import *
import argparse, shutil
import pandas as pd
DEST=OUT/'analysis'
def dumpframe(df,name):
    DEST.mkdir(parents=True,exist_ok=True);df.to_csv(DEST/name,index=False)
def paired_cells(df,keys):
    cells=df.groupby(keys+['method'],dropna=False)[['rmse','mae','mse']].mean().reset_index();rows=[]
    for identity,g in cells.groupby(keys,dropna=False):
        identity=(identity,) if len(keys)==1 else identity
        a=g.set_index('method')
        if 'original' not in a.index or 'our' not in a.index:continue
        row=dict(zip(keys,identity))
        for metric in ['rmse','mae','mse']:
            row['original_'+metric]=float(a.loc['original',metric]);row['our_'+metric]=float(a.loc['our',metric]);row[metric+'_gain_pct']=100*(1-float(a.loc['our',metric]/a.loc['original',metric]))
        rows.append(row)
    return cells,pd.DataFrame(rows)
def existing():
    cfg=read(OUT/'paper_suite/contract.json');paths=list((OUT/'paper_suite/results').glob('*.json'));assert len(paths)==len(cfg['cases']);rows=[]
    for path in paths:
        z=read(path);meta=z['metadata'];kind=meta.get('family',z['family']);cond=meta.get('setting',meta.get('condition',''))
        for name,v in z['metrics'].items():
            rows.append(dict(index=z['index'],family=kind,scene=meta['scene'],seed=meta['seed'],block=meta['block'],eps=float(meta['eps']),N=int(meta.get('N',2048)),
                rho=float(meta.get('rho',.6)),condition=cond,cap=float(meta.get('server_cap',0)),prefix=int(meta.get('T',8)),world=int(meta.get('world',-1)),method=name,**v))
    df=pd.DataFrame(rows);dumpframe(df,'paper_suite_cases.csv')
    keys=['family','scene','eps','N','rho','condition','cap','prefix','world'];cells,paired=paired_cells(df,keys)
    dumpframe(cells,'paper_suite_means.csv');dumpframe(paired,'paper_suite_gains.csv')
    family=paired.groupby('family').agg(cells=('rmse_gain_pct','size'),rmse_mean_gain_pct=('rmse_gain_pct','mean'),mae_mean_gain_pct=('mae_gain_pct','mean'),mse_mean_gain_pct=('mse_gain_pct','mean'),
        rmse_cells_won=('rmse_gain_pct',lambda a:int((a>0).sum())),worst_rmse_gain_pct=('rmse_gain_pct','min')).reset_index();dumpframe(family,'paper_suite_family_summary.csv')
    native=df[df.family=='native'].copy();other=[];base=ROOT/'outputs/residual_native_acquisition_20261013'
    for path in (base/'results').glob('*.json'):
        z=read(path)['row'];method=z['method']
        if method in ['our','Scalar-D4','our-interpolated']:continue
        arr=packet(path.with_suffix('.npz'))['prediction'];label=f'{z["scene"]}_{z["seed"]}_{z["block"]}_{z["world"]}';truth=packet(base/f'packets/{label}.npz')['truth']
        other.append(dict(scene=z['scene'],eps=float(z['eps']),seed=z['seed'],block=z['block'],method=method,**metrics(arr,truth)))
    nd=pd.concat([native[['scene','eps','seed','block','method','rmse','mae','mse']],pd.DataFrame(other)],ignore_index=True)
    dumpframe(nd,'native_matched_cases.csv');dumpframe(nd.groupby(['scene','eps','method'])[['rmse','mae','mse']].mean().reset_index(),'native_matched_means.csv')
    # Output-domain attribution at causal prefixes; horizons are not independent runs.
    ca=df[df.family=='causal'];dumpframe(ca.groupby(['scene','world','prefix','method'])[['rmse','mae','latest_window_rmse']].mean().reset_index(),'causal_prefix_means.csv')
    print(family.to_string(index=False),flush=True)
def strong():
    cfg=read(OUT/'strong_fresh/contract.json');paths=list((OUT/'strong_fresh/results').glob('*.json'));assert len(paths)==len(cfg['cases']);rows=[]
    for path in paths:
        z=read(path);sc,pr,rep,b,w=z['case']
        for name,v in z['metrics'].items():rows.append(dict(scene=sc,prior=pr,rep=rep,block=b,eps=4. if w==0 else 1.,method=name,**v))
    df=pd.DataFrame(rows);dumpframe(df,'strong_fresh_cases.csv');means=df.groupby(['scene','eps','method'])[['rmse','mae','mse']].mean().reset_index();dumpframe(means,'strong_fresh_means.csv')
    comparisons=[];rng=np.random.default_rng(2026101520)
    for (sc,ep),g in df.groupby(['scene','eps']):
        perblock=g.groupby(['block','method'])[['rmse','mae','mse']].mean();bs=sorted(g.block.unique());B=len(bs)
        starts=rng.integers(0,B,(20000,int(np.ceil(B/4))));ix=((starts[...,None]+np.arange(4))%B).reshape(20000,-1)[:,:B]
        for name in ['original','Scalar-D10','GLS','Scalar-D6']:
            for metric in ['rmse','mae','mse']:
                n=perblock.xs('our',level='method')[metric].reindex(bs).to_numpy();o=perblock.xs(name,level='method')[metric].reindex(bs).to_numpy()
                gain=100*(1-n.mean()/o.mean());boot=100*(1-n[ix].mean(-1)/o[ix].mean(-1))
                comparisons.append(dict(scene=sc,eps=ep,baseline=name,metric=metric,gain_pct=gain,ci95_low_pct=np.quantile(boot,.025),ci95_high_pct=np.quantile(boot,.975),
                    family_adjusted_low_pct=np.quantile(boot,.025/24),family_adjusted_high_pct=np.quantile(boot,1-.025/24),blocks=B,block_wins=int((n<o).sum())))
    dumpframe(pd.DataFrame(comparisons),'strong_fresh_paired_intervals.csv')
    print(means.pivot(index=['scene','eps'],columns='method',values='rmse').to_string(),flush=True)
def more():
    for family in ['scaling','components','adaptive_attack']:
        cfg=read(OUT/f'{family}/contract.json');paths=list((OUT/f'{family}/results').glob('*.json'));expected=len(cfg['test_cases'] if family=='components' else cfg['cases']);assert len(paths)==expected,(family,len(paths),expected)
        rows=[]
        for path in paths:
            z=read(path)
            if family=='components':
                sc,pr,b,wi,variant=z['case'];meta=dict(scene=sc,prior=pr,block=b,eps=z['eps'],condition=variant,saturation=z['saturation_fraction'])
                for name,v in z['metrics'].items():rows.append(dict(**meta,method=name,**v))
            elif family=='scaling':
                sc,pr,b,ci=z['case'];meta=dict(scene=sc,prior=pr,block=b,condition=z['condition']['name'],eps=z['condition']['eps'],N=z['condition']['N'],rho=z['condition']['rho'],saturation=z['saturation_fraction'])
                for name,v in z['metrics'].items():rows.append(dict(**meta,method=name,**v))
            else:
                sc,pr,b,wi=z['case'];meta=dict(scene=sc,prior=pr,block=b,eps=z['eps'])
                for direction,mm in z['metrics'].items():
                    for name,v in mm.items():rows.append(dict(**meta,condition=direction,method=name,**v))
        df=pd.DataFrame(rows);dumpframe(df,f'{family}_cases.csv');means,paired=paired_cells(df,['scene','eps','condition']);dumpframe(means,f'{family}_means.csv');dumpframe(paired,f'{family}_gains.csv')
        if family=='components':
            comp=[]
            for (sc,ep,co),g in means.groupby(['scene','eps','condition']):
                g=g.set_index('method');comp.append(dict(scene=sc,eps=ep,condition=co,full_rmse=g.loc['full_our','rmse'],ablated_rmse=g.loc['our','rmse'],
                    full_gain_pct=100*(1-g.loc['full_our','rmse']/g.loc['our','rmse'])))
            dumpframe(pd.DataFrame(comp),'components_effect.csv')
        print(family,'complete',len(paths),flush=True)
def main_reuse():
    src=ROOT/'outputs/pair_primary_round1/analysis';DEST.mkdir(parents=True,exist_ok=True)
    for name in ['complete_rmse_wide.csv','complete_mae_wide.csv','all_case_metrics.csv','paired_comparisons.csv']:
        df=pd.read_csv(src/name)
        for field in ['method','baseline','comparison','reference','comparator']:
            if field in df:df=df[~df[field].astype(str).str.contains('half|Scalar-D4',case=False)]
        df.to_csv(DEST/('literature_'+name),index=False)
    conclusion=read(src/'conclusion.json');conclusion.pop('beats_half_cells',None)
    save(DEST/'literature_conclusion.json',conclusion)
    shutil.copy2(src/'audit.json',DEST/'literature_audit.json')
    base=read(ROOT/'outputs/pair_primary_round1/contract.json')
    save(DEST/'literature_reuse_receipt.json',dict(source=str(src.relative_to(ROOT)),files={name:r.sha(src/name) for name in ['complete_rmse_wide.csv','complete_mae_wide.csv','all_case_metrics.csv','paired_comparisons.csv','conclusion.json','audit.json']},
        source_cases=1800,worlds=6,papers_vs_configurations='Five literature method families,13 literature configurations; public-only context rows are sanity checks. Full-event task adaptations retain author backbone names.',
        original_name='our',new_name='public_pair',exact_input_packet_reuse=True,derived_table_filter='Discarded half-weight and D4 comparisons excluded; original archives preserved.'))

def fine_time():
    m=t.m
    def projection(views):
        rows=[]
        for view in views:
            bins=np.minimum(3,np.searchsorted(m.CUTS[view],m.QU,side='right')-1)
            rows.extend([(m.QW*(bins==k))@m.IP for k in range(4)])
        mat=np.array(rows);uu,ss,vv=np.linalg.svd(mat,full_matrices=False);rank=int((ss>1e-10*ss[0]).sum())
        return vv[:rank].T@vv[:rank],rank
    pc,rc=projection([0,1]);ps,rs=projection([0]);pe=pc-ps
    assert np.max(abs(pe@pe-pe))<1e-10 and np.max(abs(pc@ps-ps))<1e-10
    save(DEST/'fine_time_metric_contract.json',dict(created_utc=stamp(),status='Post-hoc mechanism diagnostic; not a new confirmatory endpoint or tuning criterion.',
        construction='Known common-uniform-clock untruncated linear measurement row spaces on the eight query nodes; Pextra=Pcomplementary-Puniform.',
        ranks=dict(complementary=rc,uniform=rs,added=rc-rs),conditions='Interpret directions under this declared reference geometry, not as the exact noisy unknown-clock information matrix.',
        comparisons='All saved component cases; same full prediction paired with each intervention. Error projection only, no new inference or parameter choice.'))
    rows=[]
    for path in (OUT/'components/results').glob('*.json'):
        z=read(path);sc,prior,b,wi,variant=z['case'];arrays=packet(path.with_suffix('.npz'))
        for name in ['our','full_our','original','full_original']:
            err=arrays[name]-arrays['truth'];rows.append(dict(scene=sc,prior=prior,block=b,eps=z['eps'],condition=variant,method=name,
                added_direction_rmse=float(np.sqrt(np.mean((err@pe)**2))),shape_rmse=float(np.sqrt(np.mean((err-err.mean(-1,keepdims=True))**2))),
                increment_rmse=float(np.sqrt(np.mean(np.diff(err,axis=-1)**2)))))
    df=pd.DataFrame(rows);dumpframe(df,'fine_time_component_cases.csv');means=df.groupby(['scene','eps','condition','method'])[['added_direction_rmse','shape_rmse','increment_rmse']].mean().reset_index();dumpframe(means,'fine_time_component_means.csv')
    contrasts=[]
    for (sc,ep,co),g in means.groupby(['scene','eps','condition']):
        g=g.set_index('method');row=dict(scene=sc,eps=ep,condition=co)
        for met in ['added_direction_rmse','shape_rmse','increment_rmse']:row[met+'_full_gain_pct']=100*(1-g.loc['full_our',met]/g.loc['our',met])
        contrasts.append(row)
    dumpframe(pd.DataFrame(contrasts),'fine_time_component_gains.csv');print('FINE-TIME DIAGNOSTICS COMPLETE',rc,rs,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');a=ap.parse_args()
    if a.mode=='existing':existing()
    elif a.mode=='strong':strong()
    elif a.mode=='more':more()
    elif a.mode=='main':main_reuse()
    elif a.mode=='fine_time':fine_time()
