"""Verify the selected correction, separately from the rejected fixed-box trial."""
from core import *
import core,anchor_deployment
DEST=OUT/'anchor_revision'

def diagnostic():
    tag='traffic_la_101_0_1_4.0';eps=4.;scene='metro'
    inp=packet(OLD/f'external/target_packets/{tag}.npz')
    old=packet(OLD/f'external/target_results/{tag}.npz')
    ref=packet(OUT/f'external/target/{tag}.npz')
    pol=read(OUT/'external/policies.json')['policies']['traffic_la']['4.0']
    cf=pol['inherited'];policy=dict(inherited=cf,weight=pol['weights']['Anchor-only'])
    aux,diag=fit(inp,scene,eps,cf,strength=.25,hard=False)
    pred,deploy_diag=anchor_deployment.predict(inp,scene,eps,policy,old['Base'])
    assert np.max(abs(pred-ref['Anchor-only']))<1e-12
    # Expanding physical bounds is a mechanism test, not another chosen model.
    wide=dict(inp,hi=inp['hi']+1e9)
    wider,wdiag=fit(wide,scene,eps,cf,strength=.25,hard=False)
    z=u.design({k:inp[k] for k in u.ALLOWLIST},eps);lo,hi,_,_=envelope(inp)
    w,comp=make_window(z,4,cf,eps,lo,hi,.25,False)
    assert comp['nullity']==2 and comp['nullspace_prior_minimum']>0
    x=np.clip(w['historical_center'],w['lower'],w['upper'])+.137
    val,g=e.smooth(w,x);step=1e-6;eye=np.eye(len(x))
    num=np.array([(e.smooth(w,x+step*v)[0]-e.smooth(w,x-step*v)[0])/(2*step) for v in eye])
    assert np.max(abs(num-g))<1e-7
    poison=dict(inp,truth=np.full_like(old['truth'],1e100),activity=np.ones(2048))
    pp,_=anchor_deployment.predict(poison,scene,eps,policy,old['Base'])
    assert np.array_equal(pp,pred)
    before=core.minimize
    def fail(*args,**kwargs):raise RuntimeError('Injected optimizer failure')
    core.minimize=fail
    try:
        fallback,fd=fit(inp,scene,eps,cf,strength=.25,hard=False)
        assert np.isfinite(fallback).all()
        assert all(v['origin']=='public_start' for v in fd['windows'])
    finally:core.minimize=before
    malformed=[]
    for key in ['counts','ng','mu','errors','rad','lo','hi','centers']:
        for value in [np.nan,np.inf]:
            bad={k:v.copy() for k,v in inp.items()};bad[key]=bad[key].astype(float);bad[key].flat[0]=value
            try:anchor_deployment.predict(bad,scene,eps,policy,old['Base'])
            except AssertionError:malformed.append(dict(field=key,value=str(value),rejected=True))
            else:raise AssertionError('Malformed packet accepted: '+key)
    # Compare old and corrected objectives on affine rays in the failed window.
    original_w,_=make_window(z,4,cf,eps,lo,hi,0.,False)
    direction=np.arange(8,dtype=float);direction-=direction.mean();direction/=np.linalg.norm(direction)
    start=w['historical_center'];rays=[]
    for axis,v in [('level',np.ones(8)/np.sqrt(8)),('slope',direction)]:
        for a in [0.,1.,2.,4.,8.,16.,32.,64.,128.,256.,512.]:
            xx=start+a*v
            rays.append(dict(direction=axis,amplitude=a,
                old_objective=e.smooth(original_w,xx)[0]+original_w['tau']*abs(original_w['D']@xx+original_w['h']).sum(),
                repaired_objective=e.smooth(w,xx)[0]+w['tau']*abs(w['D']@xx+w['h']).sum()))
    pd.DataFrame(rays).to_csv(DEST/'affine_ray.csv',index=False)
    dataset=packet(OLD/'external/data/traffic_la.npz');std=dataset['std'];mean=dataset['mean']
    np.savez_compressed(DEST/'diagnostic_case.npz',truth=old['truth'],Base=old['Base'],old=old['our'],
        legacy_auxiliary=old['auxiliary'],our=pred,auxiliary=aux,wide_auxiliary=wider,
        std=std,mean=mean)
    result=dict(case=tag,scene=scene,eps=eps,completion=comp,
        metrics={name:metrics(a,old['truth'],std) for name,a in [('Base',old['Base']),('our-002',old['our']),('our',pred),('old_auxiliary',old['auxiliary']),('auxiliary',aux)]},
        physical_maximum={name:float((a*std[:,None,None]+mean[:,None,None]).max()) for name,a in [('truth',old['truth']),('our-002',old['our']),('our',pred),('auxiliary',aux)]},
        wide_bound_auxiliary_max_difference=float(abs(wider-aux).max()),wide_bound_auxiliary_nrmse=metrics(wider,old['truth'])['rmse'],
        analytic_gradient_max_error=float(abs(g-num).max()),target_metadata_excluded=True,
        forced_optimizer_failure_returns_public_start=True,malformed_input_checks=malformed,
        diagnostic=diag,wide_diagnostic=wdiag,deployment=deploy_diag)
    save(DEST/'diagnostic.json',result)
    return result

def run():
    contract=read(OUT/'contract.json');revision=read(DEST/'contract.json')
    assert all(sha(ROOT/path)==value for path,value in contract['preserved'].items())
    assert sha(OUT/'report/repair.pdf')==revision['preserved_fixed_box_report']
    assert sha(Path(__file__).with_name('core.py'))==revision['core_sha']
    assert read(DEST/'stress.json')['status']=='PASS'
    original_contract=read(r.OUT/'contract.json');rows=[];source_rows=[]
    for phase,expected in [('original',1800),('external',480),('fresh',464)]:
        src=DEST/'target' if phase=='original' else OUT/'external/target' if phase=='external' else OUT/'fresh/external/target_results'
        files=sorted(src.glob('*.json'));assert len(files)==expected
        df=pd.read_csv(DEST/phase/'analysis/case_metrics.csv');assert len(df[df.method=='our'])==expected
        points=0;outside=0;maxdiff=0.;nonfinite=0;min_time=None
        for path in files:
            z=read(path);arrays=packet(path.with_suffix('.npz'));name='our' if phase=='original' else 'Anchor-only'
            pred=arrays[name];truth=arrays['truth'];points+=pred.size
            if phase=='original':
                sc=z['case'][0];inp_path=ROOT/original_contract['assets'][path.stem]['packet'];inp=r.infer_inputs(sc,packet(inp_path));std=r.bounds(sc)['std']
                stored=z['metrics']
            else:
                inp_path=(OLD/'external/target_packets' if phase=='external' else OUT/'fresh/external/target_packets')/path.with_suffix('.npz').name
                inp=packet(inp_path);std=inp['std'];stored=z['metrics'][name]
            nonfinite+=int((~np.isfinite(pred)).sum())
            outside+=int(((pred<inp['lo'][:,None,None]-1e-12)|(pred>inp['hi'][:,None,None]+1e-12)).sum())
            computed=metrics(pred,truth,std)
            for metric,value in computed.items():maxdiff=max(maxdiff,abs(value-stored[metric]))
            source_rows.append(dict(phase=phase,case=path.stem,prediction=str(path.with_suffix('.npz').relative_to(ROOT)).replace('\\','/'),
                array=name,packet=str(inp_path.relative_to(ROOT)).replace('\\','/'),file_sha256=sha(path.with_suffix('.npz'))))
        assert nonfinite==0 and outside==0 and maxdiff<1e-12
        rows.append(dict(phase=phase,cases=expected,nodes=points,nonfinite_nodes=nonfinite,outside_physical=outside,max_metric_difference=maxdiff))
    pd.DataFrame(source_rows).to_csv(DEST/'prediction_index.csv',index=False)
    dg=diagnostic()
    save(DEST/'verification.json',dict(status='PASS',time_utc=stamp(),checks=rows,
        unchanged_original_manuscript=True,unchanged_rejected_candidate_report=True,
        stress_cases=144,simultaneous_failure_injections=24,invalid_input_checks=16,
        diagnostic_rmse=dg['metrics']['our']['rmse'],wide_bound_auxiliary_max_difference=dg['wide_bound_auxiliary_max_difference'],
        interpretation='Physical feasibility and root-cause regularization are verified; there is no universal prediction-accuracy or fixed-error-envelope guarantee.',
        data_role=revision['data_use'],deployment_sha=sha(Path(__file__).with_name('anchor_deployment.py'))))
    print(s.json.dumps(dict(checks=rows,diagnostic=dg['metrics'],wide_bound_difference=dg['wide_bound_auxiliary_max_difference'],physical_maximum=dg['physical_maximum']),indent=2),flush=True)

if __name__=='__main__':run()
