"""Descriptive paired analysis; exposed regression is not confirmation."""
from runtime import *
import argparse, math
sp=importlib.util.spec_from_file_location('public_reference_diagnostics',Path(__file__).with_name('simple_references.py'))
simple=importlib.util.module_from_spec(sp);sp.loader.exec_module(simple)
DEST=OUT/'analysis'
MAIN=['Base','our-002','our-anchor','our-completed','our-reselected','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+public-prior']

def paired_ci(a,b,rng):
    # Circular moving-block resampling of chronological episode means; repeats are already averaged.
    n=len(a);start=rng.integers(0,n,size=(5000,math.ceil(n/2)))
    ix=np.stack([start,(start+1)%n],axis=-1).reshape(5000,-1)[:,:n]
    dif=100*(1-a[ix].mean(1)/np.maximum(b[ix].mean(1),1e-12))
    return np.quantile(dif,[.025,.975]).tolist()

def execute():
    DEST.mkdir(parents=True,exist_ok=True);rows=[];diags=[];sat=[]
    ct=read(OUT/'contract.json');total=0
    for ph in ['original','external','fresh']:
        for ca in target_cases(ph):
            fn=OUT/f'{ph}/target/{r.label(ca)}.json';z=read(fn);total+=1
            condition=r.WORLD_NAMES[ca[-1]] if ph=='original' else 'eps'+str(int(ca[-1]))
            block=ca[2] if ph=='original' else ca[3]
            meta=dict(phase=ph,dataset=ca[0],predictor=ca[1],repeat=0 if ph=='original' else ca[2],block=block,condition=condition,eps=z['eps'])
            for name,v in z['metrics'].items():rows.append(dict(meta,method=name,**v))
            inp,_,truth,_,_=get_target(ph,ca)
            for name,v in simple.references(ph,ca[0],inp['start'],inp,truth).items():rows.append(dict(meta,method=name,**v))
            sat.append(dict(meta,saturation=z['truth_node_outside_radius']))
            for name,dg in z['diagnostics'].items():
                if name.startswith('GLS:'):
                    diags.append(dict(meta,method=name,objective=dg['objective'],old_objective=dg['original_objective'],initial=dg['initial_min_objective'],gradient=dg['gradient'],normalized_gradient=dg['normalized_gradient'],seconds=dg['seconds'],origin=dg['origin'],physical_violation=z['physical_violations'].get('GLS',0)))
    assert total==2744
    df=pd.DataFrame(rows);df.to_csv(DEST/'all_metrics.csv',index=False)
    dg=pd.DataFrame(diags);dg.to_csv(DEST/'gls_numerical_diagnostics.csv',index=False)
    pd.DataFrame(sat).to_csv(DEST/'saturation_evaluation_only.csv',index=False)
    authors=pd.read_csv(ROOT/'outputs/residual_primary_20261013/analysis/combined_primary_metrics.csv')
    authors=authors[~authors.method.str.contains('our|Base',case=False)].copy()
    authors=authors.rename(columns={'scene':'dataset','seed':'predictor'})
    authors['condition']=authors.world.map(dict(enumerate(r.WORLD_NAMES)));authors['phase']='original';authors['repeat']=0
    authors['eps']=authors.world.map({i:w['eps'] for i,w in enumerate(read(r.OUT/'contract.json')['worlds'])})
    combined=pd.concat([df,authors[df.columns.intersection(authors.columns)]],ignore_index=True)
    combined.to_csv(DEST/'metrics_with_frozen_literature.csv',index=False)
    # Retain author implementations on precisely matching two-cohort D10 packets.
    same=df[(df.phase=='original')&df.predictor.isin([101,211])&df.condition.isin(['Base','epsilon1'])].copy()
    author_rows=[]
    for path in (ROOT/'outputs/residual_author_public_selection_20261013/test_results').glob('*.json'):
        rec=read(path)['row']
        author_rows.append(dict(phase='original',dataset=rec['scene'],predictor=rec['seed'],repeat=0,block=rec['block'],condition=r.WORLD_NAMES[rec['world']],eps=rec['eps'],method=rec['name'],rmse=rec['rmse'],mae=rec['mae'],source=str(path.relative_to(ROOT))))
    assert len(author_rows)==480
    same=pd.concat([same,pd.DataFrame(author_rows)],ignore_index=True)
    same.to_csv(DEST/'same_report_author_cases.csv',index=False)
    same.groupby(['dataset','eps','method'],as_index=False)[['rmse','mae']].mean().to_csv(DEST/'same_report_author_means.csv',index=False)
    keys=['phase','dataset','condition','eps','method'];measure=['rmse','mae','mse','physical_rmse','shape_rmse','increment_rmse']
    block=df.groupby(keys+['block'],as_index=False)[measure].mean();block.to_csv(DEST/'temporal_block_metrics.csv',index=False)
    cell=combined.groupby(keys,as_index=False)[measure].mean()
    counts=df.groupby(keys,as_index=False).size().rename(columns={'size':'report_cases'})
    cell=cell.merge(counts,on=keys,how='left');cell.to_csv(DEST/'cell_summary_all.csv',index=False)
    end=cell[(cell.phase!='original')|cell.condition.isin(['Base','epsilon1'])]
    end.to_csv(DEST/'endpoint_comparison.csv',index=False)
    component=[]
    for key,part in end.groupby(['phase','dataset','eps']):
        pvt=part.set_index('method')
        for metric in ['rmse','mse','shape_rmse','increment_rmse']:
            for ref in ['Base','GLS','Scalar-D10','our-completed-auxiliary']:
                val=float(pvt.loc['our-completed',metric]);compval=float(pvt.loc[ref,metric])
                component.append(dict(zip(['phase','dataset','eps'],key),metric=metric,reference=ref,our=val,control=compval,reduction_pct=100*(1-val/max(compval,1e-15))))
    pd.DataFrame(component).to_csv(DEST/'component_attribution.csv',index=False)
    tail=[]
    for key,x in block.groupby(keys):
        rm=x.rmse.to_numpy();mm=x.mse.to_numpy()
        tail.append(dict(zip(keys,key),blocks=len(x),mean=float(rm.mean()),p90=float(np.quantile(rm,.9)),worst=float(rm.max()),top10=float(np.sort(rm)[-max(1,math.ceil(.1*len(rm))):].mean()),pooled_rmse=float(np.sqrt(mm.mean()))))
    tail=pd.DataFrame(tail);tail.to_csv(DEST/'tail_risk.csv',index=False)
    rng=np.random.default_rng(20261015);comparisons=[]
    for key,sub in block.groupby(keys[:-1]):
        pivot=sub.pivot(index='block',columns='method',values='rmse').sort_index()
        for ours in ['our-completed','our-reselected']:
            for ref in ['Base','our-002','our-anchor','GLS','Scalar-D10']:
                a=pivot[ours].to_numpy();b=pivot[ref].to_numpy();ci=paired_ci(a,b,rng)
                comparisons.append(dict(zip(keys[:-1],key),method=ours,reference=ref,blocks=len(a),improvement_pct=100*(1-a.mean()/b.mean()),ci_low=ci[0],ci_high=ci[1],block_wins=int((a<b).sum()),note='Descriptive development-set interval; circular adjacent-block bootstrap; no independent superiority claim'))
    comp=pd.DataFrame(comparisons);comp.to_csv(DEST/'paired_block_comparisons.csv',index=False)
    pol=read(OUT/'policies.json');pr=[]
    for ph,sets in pol['policies'].items():
        for name,budgets in sets.items():
            for ep,v in budgets.items():
                for variant in ['primary','reselected']:
                    x=v[variant];pr.append(dict(phase=ph,dataset=name,eps=float(ep),variant=variant,partner=x['partner'],weight=x['weight'],configuration=x['config']['id'],public_objective=x['public_objective']))
    pd.DataFrame(pr).to_csv(DEST/'frozen_policies.csv',index=False)
    pd.json_normalize(pol['forward_public']).to_csv(DEST/'public_forward_validation.csv',index=False)
    preserved={f:sha(ROOT/f)==h for f,h in ct['paper_hashes'].items()}
    primary=comp[(comp.method=='our-completed')&(comp.reference=='our-anchor')]
    og=primary[primary.phase=='original'];viol=int((dg.objective>dg.initial+1e-8).sum());stationary=int((dg.normalized_gradient>1e-6).sum())
    summary=dict(evaluated=total,public_cases=432,paper_unchanged=all(preserved.values()),paper_files_checked=len(preserved),
        gls_solves=len(dg),objective_start_violations=viol,normalized_stationarity_flags=stationary,
        max_normalized_gradient=float(dg.normalized_gradient.max()),
        original_primary_regression_mean_pct=float(-og.improvement_pct.mean()),original_primary_worst_cell_regression_pct=float(-og.improvement_pct.min()),
        preservation_screen_pass=bool(-og.improvement_pct.mean()<=2 and -og.improvement_pct.min()<=5),
        completion_status='Fixed-report regression and public reselection complete. All targets here were previously exposed.',
        comparison_scope='Principal strong control: independently publicly selected completed GLS; Scalar-D10 is a temporal-component control. Authors retained by exact protocol.',
        saturation_definition='Fraction of latent target field nodes outside encoder radius; diagnostic only, not raw event saturation or a deployment feature.')
    save(DEST/'summary.json',summary);print(json.dumps(summary,indent=2));print(end[end.method.isin(['Base','our-anchor','our-completed','our-reselected','GLS','Scalar-D10'])].pivot(index=['dataset','eps'],columns='method',values='rmse').round(6).to_string())

if __name__=='__main__':execute()
