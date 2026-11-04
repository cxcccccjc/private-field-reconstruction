from followup_common import *
import argparse
import pandas as pd
from scipy.optimize import minimize

def register():
    assert not (OUT/'contract.json').exists()
    a=read(HOUR/'analysis/conclusion.json')
    sw=pd.read_csv(HOUR/'analysis/solver_windows.csv')
    flagged=sw[sw.gap>1e-4][['case','scene','world','window','gap']].to_dict('records')
    # All numerical flags, plus fixed normal windows chosen without error scores.
    controls=[]
    for sc in r.SCENES:
        for wi in [0,1,3]:
            for b in [0,12,25,37]:
                sub=sw[(sw['case']==f'{sc}_101_0_{b}_{wi}')&(sw['window']==0)]
                if len(sub) and float(sub.iloc[0].gap)<=1e-4:
                    controls+=sub[['case','scene','world','window','gap']].to_dict('records')
    save(OUT/'contract.json',dict(created_utc=stamp(),authorization='User authorized complete follow-up after the prior one-hour turn.',
        previous_hour_complete=True,previous_contract_sha=r.sha(HOUR/'contract.json'),
        unchanged='Frozen public policies, original reconstruction, neural forecasts, complete-event acquisition, complementary groups and D10 releases.',
        gate='Assess the existing registered mean episode-NRMSE endpoint without changing it; separate numerical sensitivity, squared-risk and station transfer. A pass is conditional average superiority, not uniform or tail-risk dominance.',
        numerical_jobs=flagged+controls,numerical_flag_threshold=1e-4,
        numerical_solver='Same objective and constraints; deterministic original/public starts, scaled SLSQP with tighter tolerances. Select by feasible objective only, never target error. Preserve primary predictions; report sensitivity separately.',
        tail_analysis='All 4104 cases, per-window/query errors, cross-error decomposition and temporal concentration. Post-hoc diagnostic, not a new confirmatory endpoint.',
        excluded=['D4','fixed half-weight','discarded intermediate ensembles'],
        stage2='After conditional primary superiority is established, finish matched literature/strong controls, calibration stability, attacks, sweeps, causal/native replay, component/mismatch checks and isolated costs.',
        artifacts_preserved=frozen()['preserved_manuscript'],sources={str(Path(z).relative_to(ROOT)):r.sha(z) for z in [__file__,Path(__file__).with_name('followup_common.py')]}))
    print('REGISTERED',len(flagged),'flags',len(controls),'normal controls',flush=True)

def tail():
    rows=[];windows=[];qs=[];fc=frozen()
    for path in sorted((HOUR/'results').glob('*.npz')):
        sc,prior,rep,b,wi=path.stem.split('_');prior,rep,b,wi=map(int,[prior,rep,b,wi])
        z=packet(path);a=fc['policies'][sc][str(float(fc['worlds'][wi]['eps']))]['weight']
        er=z['original']-z['truth'];diff=z['auxiliary']-z['original'];en=z['our']-z['truth']
        cross=2*a*er*diff;quadratic=a*a*diff*diff
        assert np.max(abs(en**2-er**2-cross-quadratic))<1e-10
        base=dict(case=path.stem,scene=sc,prior=prior,rep=rep,block=b,world=wi)
        rows.append(dict(**base,original_mse=float(np.mean(er**2)),our_mse=float(np.mean(en**2)),
            cross=float(cross.mean()),quadratic=float(quadratic.mean()),delta=float(np.mean(en**2-er**2)),
            original_rmse=float(np.sqrt(np.mean(er**2))),our_rmse=float(np.sqrt(np.mean(en**2))),
            original_p95=float(np.quantile(abs(er),.95)),our_p95=float(np.quantile(abs(en),.95))))
        for cidx in range(er.shape[0]):
            for ti in range(er.shape[1]):
                x=er[cidx,ti];y=en[cidx,ti]
                windows.append(dict(**base,channel=cidx,window=ti,truth_mean=float(z['truth'][cidx,ti].mean()),
                    original_mse=float(np.mean(x*x)),our_mse=float(np.mean(y*y)),delta=float(np.mean(y*y-x*x)),
                    original_bias=float(x.mean()),our_bias=float(y.mean())))
            for qi in range(er.shape[-1]):
                qs.append(dict(**base,channel=cidx,query=qi,original_mse=float(np.mean(er[cidx,:,qi]**2)),
                    our_mse=float(np.mean(en[cidx,:,qi]**2))))
    dest=OUT/'tail';dest.mkdir(parents=True,exist_ok=True)
    a=pd.DataFrame(rows);w=pd.DataFrame(windows)
    a.to_csv(dest/'case_risk.csv',index=False);w.to_csv(dest/'window_risk.csv',index=False)
    pd.DataFrame(qs).to_csv(dest/'query_risk.csv',index=False)
    cells=a.groupby(['scene','world']).mean(numeric_only=True).reset_index()
    cells['pooled_mse_reduction_pct']=100*(1-cells.our_mse/cells.original_mse)
    cells.to_csv(dest/'cell_risk.csv',index=False)
    blocks=a.groupby(['scene','world','block']).mean(numeric_only=True).reset_index()
    blocks.to_csv(dest/'block_risk.csv',index=False)
    w.sort_values('delta',ascending=False).head(100).to_csv(dest/'largest_window_deteriorations.csv',index=False)
    details=[]
    for (sc,wi),g in blocks.groupby(['scene','world']):
        total=float(g.delta.sum());pos=g[g.delta>0].sort_values('delta',ascending=False)
        details.append(dict(scene=sc,world=int(wi),blocks_worse=int((g.delta>0).sum()),total_blocks=len(g),
            net_delta_sum=total,positive_delta_sum=float(pos.delta.sum()),
            top3_positive_share=float(pos.head(3).delta.sum()/pos.delta.sum()) if len(pos) else 0,
            largest_blocks=pos.head(3)[['block','delta']].to_dict('records')))
    save(dest/'summary.json',dict(cases=len(a),windows=len(w),identity_max_abs_error_below=1e-10,
        scope='Diagnostic decomposition on all existing cases; not used to tune policies.',cells=cells.to_dict('records'),concentration=details))
    print(cells[['scene','world','pooled_mse_reduction_pct']].to_string(index=False),flush=True)

def strict(w,xold):
    D=w.get('D',t.D2);w=dict(w,D=D)
    h=w['h'];tau=w['tau'];lo=w['lower'];hi=w['upper'];k=len(D)
    caps=np.maximum(abs(np.maximum(D,0)@hi+np.minimum(D,0)@lo+h),abs(np.maximum(D,0)@lo+np.minimum(D,0)@hi+h))+1e-8
    bounds=list(zip(lo,hi))+[(0.,float(v)) for v in caps]
    E=np.r_[np.c_[-D,np.eye(k)],np.c_[D,np.eye(k)]];offset=np.r_[-h,h]
    cons=[dict(type='ineq',fun=lambda y:E@y+offset,jac=lambda y:E)]
    def val(x):return float(e.smooth(w,x)[0]+tau*abs(D@x+h).sum())
    best=(val(xold),xold.copy());starts=[xold,np.clip(w['center'],lo,hi),np.clip(np.zeros(8),lo,hi)]
    tries=[]
    for x0 in starts:
        for scale in [1.,128.,float(u.N)]:
            def fun(y):
                v,g=e.smooth(w,y[:8]);return scale*(v+tau*y[8:].sum()),scale*np.r_[g,np.full(k,tau)]
            sol=minimize(fun,np.r_[x0,abs(D@x0+h)],jac=True,method='SLSQP',bounds=bounds,constraints=cons,
                options=dict(ftol=1e-14,maxiter=2000))
            xx=sol.x[:8];vv=val(xx)
            feasible=bool(np.all(xx>=lo-1e-8) and np.all(xx<=hi+1e-8) and np.min(E@sol.x+offset)>=-1e-7)
            tries.append(dict(value=vv,success=bool(sol.success),iterations=int(sol.nit),scale=scale,feasible=feasible))
            if feasible and vv<best[0]:best=(vv,xx.copy())
            x0=best[1]
            if q.stationarity(w,best[1])<1e-8:break
    return best[1],dict(old_objective=val(xold),new_objective=best[0],old_gap=q.stationarity(w,xold),
        new_gap=q.stationarity(w,best[1]),attempts=tries,global_optimality_claimed=False)

def numerical(chunk,chunks):
    cfg=read(OUT/'contract.json');jobs=cfg['numerical_jobs'][chunk::chunks];fc=frozen();cache={}
    for j,job in enumerate(jobs):
        key=job['case'];wi=int(job['window']);dst=OUT/'numerical'/f'{key}_w{wi}.json'
        if dst.exists():continue
        sc=job['scene'];world=fc['worlds'][int(job['world'])];eps=world['eps'];policy=fc['policies'][sc][str(float(eps))]
        pk=packet(HOUR/'packets'/f'{key}.npz');pred=packet(HOUR/'results'/f'{key}.npz')
        with r.population(int(pk['ng'].sum())):
            z=u.design({k:pk[k] for k in u.ALLOWLIST},eps)
            w=e.make_window(z,wi,policy['config'],eps) if policy['partner'].startswith('previous') else q.make_window(z,wi,policy['config'],eps)
            w['D']=w.get('D',t.D2)
            xold=((pred['auxiliary']-pk['mu'])/z['R'][...,None]).reshape(-1,8)[wi]
            st=time.perf_counter();xnew,diag=strict(w,xold);seconds=time.perf_counter()-st
        aux=pk['mu'].reshape(-1,8)[wi]+z['R'].ravel()[wi]*xnew
        old=pred['original'].reshape(-1,8)[wi];original_new=pred['our'].reshape(-1,8)[wi];truth=pred['truth'].reshape(-1,8)[wi]
        new=old+policy['weight']*(aux-old)
        dst.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dst.with_suffix('.npz'),auxiliary=aux,our=new,old_our=original_new,truth=truth)
        save(dst,dict(**job,seconds=seconds,diagnostic=diag,old_metrics=metrics(original_new,truth),new_metrics=metrics(new,truth)))
        if j%10==0:print('NUMERIC',chunk,j,len(jobs),key,wi,diag['old_gap'],diag['new_gap'],flush=True)
    save(OUT/f'numerical_worker_{chunk}.json',dict(complete=True,jobs=len(jobs)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='tail':tail()
    elif a.mode=='numerical':numerical(a.chunk,a.chunks)
