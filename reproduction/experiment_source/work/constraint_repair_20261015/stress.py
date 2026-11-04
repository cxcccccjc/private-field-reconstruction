from core import *
import core

def run():
    policies=read(OLD/'external/policies.json')['policies'];rows=[];failures=[]
    perturbations=['nominal','radius_quarter','radius_four','error_tenth','error_ten','wide_physical','mu_above_physical','mu_below_physical']
    for key in policies:
        sc=read(OLD/'contract.json')['datasets'][key]['source_scene']
        for eps in [1.,4.]:
            pol=policies[key][str(eps)]['our'];raw=packet(OLD/f'external/public_packets/{key}_101_0_0_{eps}.npz')
            for sign in ['positive','negative','null']:
                for variant in perturbations:
                    inp={k:v.copy() for k,v in raw.items()};counts=np.zeros_like(inp['counts'])
                    ids=[0,2,4,6] if sign=='positive' else [1,3,5,7] if sign=='negative' else [8,9]
                    for g,n in enumerate(inp['ng']):
                        for j,k in enumerate(ids):counts[:,:,g,k]=int(n)//len(ids)+(j<int(n)%len(ids))
                    inp['counts']=counts
                    if variant=='radius_quarter':inp['rad']*=.25
                    if variant=='radius_four':inp['rad']*=4
                    if variant=='error_tenth':inp['errors']*=.1
                    if variant=='error_ten':inp['errors']*=10
                    if variant=='wide_physical':inp['hi']+=1e9;inp['lo']-=1e9
                    if variant=='mu_above_physical':inp['mu'][:]=inp['hi'][:,None,None]+1e6
                    if variant=='mu_below_physical':inp['mu'][:]=inp['lo'][:,None,None]-1e6
                    if variant.startswith('mu_'):
                        # Keep the registered public predictor and encoder centers consistent.
                        # The initial harness left stale centers and correctly hit input validation.
                        inp['centers']=np.repeat((inp['mu']@m.IP.T)[:,:,None,:],2,axis=2)
                    try:
                        pred,diag=fit(inp,sc,eps,pol);lo,hi,_,_=envelope(inp)
                        assert np.isfinite(pred).all() and np.all(pred>=lo) and np.all(pred<=hi)
                        guarded=mix(raw['mu'],pred,pol['weight'],inp)
                        assert np.isfinite(guarded).all() and np.all(guarded>=lo) and np.all(guarded<=hi)
                        rows.append(dict(dataset=key,eps=eps,histogram=sign,perturbation=variant,pass_check=True,
                            max_absolute_output=float(abs(pred).max()),max_envelope_width=float((hi-lo).max()),diagnostic=diag))
                    except Exception as exc:
                        failures.append(dict(dataset=key,eps=eps,histogram=sign,perturbation=variant,error=repr(exc)))
            print('STRESS',key,eps,'pass',len(rows),'fail',len(failures),flush=True)
    # Directly exercise all two runtime routes under solver failure and nonfinite result.
    failrows=[]
    raw=packet(OLD/'external/public_packets/traffic_la_101_0_0_4.0.npz')
    for family in ['structured','retained']:
        pol=policies['traffic_la']['4.0']['our'] if family=='structured' else dict(partner='Scalar-D10',config={})
        attr='minimize' if family=='structured' else 'fit_candidate';saved=getattr(core,attr)
        def broken(*args,**kwargs):raise RuntimeError('Injected optimizer failure')
        setattr(core,attr,broken)
        try:
            pred,diag=fit(raw,'metro',4.,pol);lo,hi,_,_=envelope(raw)
            assert np.isfinite(pred).all() and np.all(pred>=lo) and np.all(pred<=hi)
            failrows.append(dict(route=family,pass_check=True,diagnostics=diag))
        finally:setattr(core,attr,saved)
    # Exact flat-ray confirmation: the added prior grows where curvature is zero.
    inp={k:raw[k] for k in u.ALLOWLIST};z=u.design(inp,4.);lo,hi,_,_=envelope(inp)
    pol=policies['traffic_la']['4.0']['our'];w0,_=make_window(z,0,pol,4.,lo,hi,0.,False);w1,comp=make_window(z,0,pol,4.,lo,hi,.25,False)
    ray=[];direction=np.linspace(-1,1,8);assert np.max(abs(w1['D']@direction))<1e-12
    for amplitude in [0.,1.,2.,4.,8.,16.,32.,64.,128.]:
        xx=z['prior_center'][0]+amplitude*direction
        ray.append(dict(amplitude=amplitude,old_objective=e.smooth(w0,xx)[0]+w0['tau']*abs(w0['D']@xx+w0['h']).sum(),
            repaired_objective=e.smooth(w1,xx)[0]+w1['tau']*abs(w1['D']@xx+w1['h']).sum()))
    assert ray[-1]['repaired_objective']>ray[-2]['repaired_objective']
    pd.DataFrame(ray).to_csv(OUT/'affine_ray.csv',index=False)
    save(OUT/'stress.json',dict(status='PASS' if not failures else 'FAIL',tested=len(rows)+len(failures),passed=len(rows),
        failures=failures,cases=rows,injected_failure=failrows,scope='Numerical stress; no accuracy ground truth and no distributional realism claim.'))
    print('STRESS RESULT',len(rows),failures,flush=True)

if __name__=='__main__':run()
