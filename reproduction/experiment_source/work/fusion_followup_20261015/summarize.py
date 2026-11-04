from followup_common import *
import argparse
import pandas as pd
def numerical():
    cfg=read(OUT/'contract.json');paths=list((OUT/'numerical').glob('*.json'))
    assert len(paths)==len(cfg['numerical_jobs']);rows=[];updates={}
    for path in paths:
        z=read(path);d0=z['diagnostic'];rows.append(dict(case=z['case'],scene=z['scene'],world=z['world'],window=z['window'],
            old_gap=d0['old_gap'],new_gap=d0['new_gap'],old_objective=d0['old_objective'],new_objective=d0['new_objective'],
            objective_change=d0['new_objective']-d0['old_objective'],old_mse=z['old_metrics']['mse'],new_mse=z['new_metrics']['mse']))
        assert d0['new_objective']<=d0['old_objective']+1e-10
        updates.setdefault(z['case'],[]).append((z['window'],packet(path.with_suffix('.npz'))['our']))
    rr=[]
    for path in sorted((HOUR/'results').glob('*.npz')):
        z=packet(path);new=z['our'].copy()
        for wi,pred in updates.get(path.stem,[]):new.reshape(-1,8)[wi]=pred
        sc,pr,rep,b,wo=path.stem.split('_')
        for method,pred in [('original',z['original']),('frozen',z['our']),('refined',new)]:
            rr.append(dict(case=path.stem,scene=sc,world=int(wo),method=method,**metrics(pred,z['truth'])))
    df=pd.DataFrame(rows);df.to_csv(OUT/'numerical/window_summary.csv',index=False)
    allmetrics=pd.DataFrame(rr);allmetrics.to_csv(OUT/'numerical/case_sensitivity.csv',index=False)
    cell=allmetrics.groupby(['scene','world','method'])[['rmse','mae','mse']].mean().unstack('method');out=[]
    for (sc,wo),row in cell.iterrows():
        v=dict(scene=sc,world=wo)
        for met in ['rmse','mae','mse']:
            for name in ['frozen','refined']:v[f'{name}_{met}_gain_pct']=100*(1-row[met,name]/row[met,'original'])
        out.append(v)
    summary=pd.DataFrame(out);summary.to_csv(OUT/'numerical/cell_sensitivity.csv',index=False)
    report=dict(complete=True,windows=len(df),target_case_count=len(allmetrics)//3,
        all_refined_objectives_no_higher=True,old_gaps_above_1e4=int((df.old_gap>1e-4).sum()),new_gaps_above_1e4=int((df.new_gap>1e-4).sum()),
        mean_nrmse_gain_frozen_pct=float(summary.frozen_rmse_gain_pct.mean()),mean_nrmse_gain_refined_pct=float(summary.refined_rmse_gain_pct.mean()),
        max_cell_gain_change_percentage_points=float(abs(summary.refined_rmse_gain_pct-summary.frozen_rmse_gain_pct).max()),
        co2_squared_risk_still_worse_worlds=summary[(summary.scene=='occupancy')&(summary.refined_mse_gain_pct<0)].world.tolist(),
        interpretation='More optimizer effort on flagged cases does not establish global optimality. A selected subgradient at clipped plateaus can yield a nonzero linear gap; do not treat every gap as a true descent direction. Primary predictions remain frozen; refined outputs are sensitivity only.')
    save(OUT/'numerical/summary.json',report);print(json.dumps(report,indent=2),flush=True)

def transfer():
    cfg=read(OUT/'transfer/contract.json');paths=list((OUT/'transfer/results').glob('*.json'));assert len(paths)==len(cfg['cases'])
    rows=[]
    for path in paths:
        z=read(path);g,pr,rep,b,ep=z['case']
        for name,v in z['metrics'].items():rows.append(dict(group=g,prior=pr,rep=rep,block=b,eps=ep,method=name,**v))
    df=pd.DataFrame(rows);df.to_csv(OUT/'transfer/case_metrics.csv',index=False)
    means=df.groupby(['group','eps','method'])[['rmse','mae','mse']].mean().reset_index();means.to_csv(OUT/'transfer/cell_summary.csv',index=False)
    rng=np.random.default_rng(2026101513);result=[]
    # Paired groups share city/time dependence: resample common temporal indices.
    for met in ['rmse','mae','mse']:
        g=df.groupby(['group','eps','block','method'])[met].mean().unstack('method')
        o=g['original'].to_numpy().reshape(2,2,20);n=g['our'].to_numpy().reshape(2,2,20)
        start=rng.integers(0,20,(20000,5));ix=((start[:,:,None]+np.arange(4))%20).reshape(20000,20)
        om=o[...,ix].mean(-1);nm=n[...,ix].mean(-1);boot=(1-nm/om).mean((0,1))*100
        point=float((1-n.mean(-1)/o.mean(-1)).mean()*100)
        result.append(dict(metric=met,gain_pct=point,ci95=list(np.quantile(boot,[.025,.975]))))
    save(OUT/'transfer/summary.json',dict(complete=True,cases=len(paths),cells=means.to_dict('records'),statistics=result,
        interval_scope='Conditional city-specific temporal-block intervals, common block draws across both groups. Same city and previously exposed station family; no independent new-dataset claim.'))
    print(json.dumps(result,indent=2),flush=True)

def gate():
    a=read(HOUR/'analysis/conclusion.json');n=read(OUT/'numerical/summary.json');tr=read(OUT/'transfer/summary.json')
    save(OUT/'confirmation_decision.json',dict(created_utc=stamp(),primary_predeclared_average_gate=a['conditional_primary_gate_pass'],
        primary=a['primary_statistics'],numerical=n,transfer_statistics=tr['statistics'],
        decision='Proceed to the complete paper experiments to evaluate the supported mean-error improvement and its limits. No universal or tail-risk superiority is asserted, and the retained manuscript is not replaced automatically.',
        warranted='Frozen fusion improves predeclared mean episode NRMSE under the retained18 conditions; six policies are not retuned using target outcomes.',
        unwarranted=['95% probability of being better in every future deployment','pooled squared-risk dominance in CO2','global nonlinear optimization certificate','independent unseen-city replication'],
        remaining='Complete robustness, calibration, controls, components, native replay and cost evidence before publication recommendation.'))
    print('CONDITIONAL PRIMARY GATE RECORDED; paper-stage evidence authorized',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');a=ap.parse_args()
    if a.mode=='numerical':numerical()
    elif a.mode=='transfer':transfer()
    elif a.mode=='gate':gate()
