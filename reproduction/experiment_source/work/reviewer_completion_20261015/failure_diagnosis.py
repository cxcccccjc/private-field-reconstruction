"""Post-test diagnosis of the largest regression; never changes a policy/result."""
from supplement_runtime import *
from external import fit_candidate
from external_data import load


def run():
    metrics_df=pd.read_csv(OUT/'external/analysis/case_metrics.csv')
    pivot=metrics_df.pivot(index=['dataset','predictor','repetition','block','eps'],columns='method',values='mse')
    case=(pivot['our']-pivot['Base']).idxmax()
    key,se,rep,b,eps=case;tag=f'{key}_{se}_{rep}_{b}_{eps}'
    pk=packet(OUT/f'external/target_packets/{tag}.npz')
    result=packet(OUT/f'external/target_results/{tag}.npz')
    cf=read(OUT/'external/policies.json')['policies'][key][str(eps)]['our']
    dd=load(key)
    replay,diag=fit_candidate(dd['name'],pk,eps,cf['partner'],cf['config'])
    delta=float(np.max(abs(replay-result['auxiliary'])))
    assert delta<1e-8
    z=u.design(pk,eps);wf=np.mean((replay-result['truth'])**2,axis=-1)
    wi=int(wf.argmax());w=e.make_window(z,wi,cf['config'],eps)
    mu=z['mu'].reshape(-1,8)[wi];radius=z['R'].ravel()[wi]
    truth=result['truth'].reshape(-1,8)[wi]
    bad=(replay.reshape(-1,8)[wi]-mu)/radius
    _,box,_=u.fit(z,cf['config']);initial=box[wi]
    # This is an objective diagnostic at fixed reports. True errors are scored
    # after each diagnostic field is constructed; no diagnostic is deployed.
    rows=[];node_rows=[]
    def evaluate(label,x,scale=None):
        prob,jac=e.exact_law(x,w['a'],w['weights'],eps)
        val,grad=e.smooth(w,x);curv=e.t.D2@x+w['h']
        penalty=float(w['tau']*abs(curv).sum())
        field=mu+radius*x
        row=dict(candidate=label,scale=scale,objective=val+penalty,smooth=val,
            curvature_l1=float(abs(curv).sum()),penalty=penalty,
            residual_min=float(x.min()),residual_max=float(x.max()),
            field_nrmse=float(np.sqrt(np.mean((field-truth)**2))),
            field_min=float(field.min()),field_max=float(field.max()),
            probability_distance_to_returned=float(abs(prob-e.exact_law(bad,w['a'],w['weights'],eps)[0]).max()),
            jacobian_frobenius=float(np.linalg.norm(jac)),
            feasible=bool(np.all(x>=w['lower']-1e-8) and np.all(x<=w['upper']+1e-8)))
        rows.append(row)
        for k in range(8):node_rows.append(dict(candidate=label,node=k,residual=x[k],prediction=field[k],truth=truth[k],public=mu[k]))
    evaluate('returned',bad)
    evaluate('box_start',initial)
    # Second differences leave both a constant and an affine slope unpenalized.
    grid=np.arange(8,dtype=float)
    affine_coeff=np.linalg.lstsq(np.c_[np.ones(8),grid],bad,rcond=None)[0]
    affine=np.c_[np.ones(8),grid]@affine_coeff
    # Hold the returned first coordinate and vary only the affine slope.
    for scale in [0.,.001,.002,.005,.01,.02,.05,.1,.2,.5,1.]:
        evaluate('affine_ray',bad[0]+scale*(bad[-1]-bad[0])*grid/7,scale)
    evaluate('base',(result['Base'].reshape(-1,8)[wi]-mu)/radius)
    dest=OUT/'external/failure_diagnosis';dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'objective_ray.csv',index=False)
    pd.DataFrame(node_rows).to_csv(dest/'node_values.csv',index=False)
    raw=dd['y']*dd['std'][None,:,None]+dd['mean'][None,:,None]
    summary=dict(created_utc=stamp(),case=list(case),selection='Largest our-minus-Base episode MSE among all registered target executions; descriptive post-test diagnosis.',
        auxiliary_replay_max_difference=delta,window=wi,configuration=cf,
        original_solver_diagnostic=diag['fit']['windows'][wi],
        quadratic_prior_operator_norm=float(np.linalg.norm(w['P'])),
        second_difference_constant_null=float(abs(e.t.D2@np.ones(8)).max()),
        second_difference_linear_null=float(abs(e.t.D2@grid).max()),
        returned_affine_max_deviation=float(abs(bad-affine).max()),
        radius=float(radius),mean=float(dd['mean'][0]),std=float(dd['std'][0]),
        declared_physical_bounds=read(OUT/'contract.json')['datasets'][key]['physical_bounds'],
        raw_train_range=[float(raw[:dd['te']].min()),float(raw[:dd['te']].max())],
        raw_test_range=[float(raw[dd['ve']:].min()),float(raw[dd['ve']:].max())],
        returned_window_physical_values=(replay.reshape(-1,8)[wi]*dd['std'][0]+dd['mean'][0]).tolist(),
        observation='A clipped report likelihood with zero quadratic anchoring and a second-difference penalty can weakly constrain an affine residual ramp. A stationarity check does not establish predictive adequacy or global identifiability. The predeclared broad physical box permits the observed excursion.',
        no_policy_or_main_result_change=True,no_stabilized_method_claimed=True)
    save(dest/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,default=p.json_default,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':run()
