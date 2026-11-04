from core import *
import core,anchor_deployment

def run():
    rows=[];failures=[];checks=[];policies=read(OLD/'external/policies.json')['policies']
    variants=['nominal','radius_quarter','radius_four','error_tenth','error_ten','wide_physical','mu_above_physical','mu_below_physical']
    for key in policies:
        sc=read(OLD/'contract.json')['datasets'][key]['source_scene']
        for ep in [1.,4.]:
            source=packet(OLD/f'external/public_packets/{key}_101_0_0_{ep}.npz');pol=policies[key][str(ep)]['our']
            for sign in ['positive','negative','null']:
                for variant in variants:
                    inp={k:v.copy() for k,v in source.items()};cnt=np.zeros_like(inp['counts'])
                    ids=[0,2,4,6] if sign=='positive' else [1,3,5,7] if sign=='negative' else [8,9]
                    for g,n in enumerate(inp['ng']):
                        for j,k in enumerate(ids):cnt[:,:,g,k]=int(n)//len(ids)+(j<int(n)%len(ids))
                    inp['counts']=cnt
                    if variant=='radius_quarter':inp['rad']*=.25
                    if variant=='radius_four':inp['rad']*=4
                    if variant=='error_tenth':inp['errors']*=.1
                    if variant=='error_ten':inp['errors']*=10
                    if variant=='wide_physical':inp['lo']-=1e9;inp['hi']+=1e9
                    if variant=='mu_above_physical':inp['mu'][:]=inp['hi'][:,None,None]+1e6
                    if variant=='mu_below_physical':inp['mu'][:]=inp['lo'][:,None,None]-1e6
                    if variant.startswith('mu_'):inp['centers']=np.repeat((inp['mu']@m.IP.T)[:,:,None,:],2,axis=2)
                    try:
                        pred,diag=fit(inp,sc,ep,pol,strength=.25,hard=False)
                        assert np.isfinite(pred).all() and np.all(pred>=inp['lo'][:,None,None]) and np.all(pred<=inp['hi'][:,None,None])
                        excess=0.;nullmin=[]
                        if 'windows' in diag:
                            z=u.design({k:inp[k] for k in u.ALLOWLIST},ep);lo,hi,_,_=envelope(inp)
                            for i,wd in enumerate(diag['windows']):
                                w,comp=make_window(z,i,pol,ep,lo,hi,.25,False)
                                x=((pred-z['mu'])/z['R'][...,None]).reshape(-1,8)[i]
                                start=np.clip(w['historical_center'],w['lower'],w['upper'])
                                val=e.smooth(w,x)[0]+w['tau']*abs(w['D']@x+w['h']).sum()
                                init=e.smooth(w,start)[0]+w['tau']*abs(w['D']@start+w['h']).sum()
                                ex=(val-init)/(1+abs(init));excess=max(excess,float(ex));assert ex<1e-7
                                if comp['nullity']:
                                    nullmin.append(comp['nullspace_prior_minimum']);assert nullmin[-1]>0
                        rows.append(dict(dataset=key,eps=ep,histogram=sign,perturbation=variant,pass_check=True,
                            certificate_relative_excess=excess,completed_minimum=min(nullmin) if nullmin else None,
                            maximum_output=float(abs(pred).max()),diagnostics=diag))
                    except Exception as ex:failures.append(dict(dataset=key,eps=ep,histogram=sign,perturbation=variant,error=repr(ex)))
            rp=read(OUT/'external/policies.json')['policies'][key][str(ep)]
            deployment_policy=dict(inherited=rp['inherited'],weight=rp['weights']['Anchor-only'])
            ca=f'{key}_101_0_0_{ep}';pk=packet(OLD/f'external/target_packets/{ca}.npz');ref=packet(OUT/f'external/target/{ca}.npz')
            actual,_=anchor_deployment.predict(pk,sc,ep,deployment_policy,ref['Base'])
            assert np.max(abs(actual-ref['Anchor-only']))<1e-12
            before=core.fit
            def fail(*a,**k):raise RuntimeError('Injected auxiliary failure')
            core.fit=fail
            try:
                for value in [np.nan,np.inf,-np.inf,1e100]:
                    result,_=anchor_deployment.predict(pk,sc,ep,deployment_policy,np.full_like(ref['Base'],value))
                    assert np.isfinite(result).all() and np.all(result>=pk['lo'][:,None,None]) and np.all(result<=pk['hi'][:,None,None])
            finally:core.fit=before
            checks.append(dict(dataset=key,eps=ep,normal_max_difference=float(abs(actual-ref['Anchor-only']).max()),simultaneous_failure_injections=4))
            print('ANCHOR STRESS',key,ep,len(rows),len(failures),flush=True)
    save(OUT/'anchor_revision/stress.json',dict(status='PASS' if not failures else 'FAIL',passed=len(rows),failures=failures,cases=rows,deployment_checks=checks,
        guarantee='No claim of confinement to a fixed public-error box; valid physical bounds, completion of unpenalized directions, objective no worse than the feasible public start.'))
    assert not failures,failures

if __name__=='__main__':run()
