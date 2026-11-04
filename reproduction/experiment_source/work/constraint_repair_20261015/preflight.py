from core import *
import core


def run():
    policy=read(OLD/'external/policies.json')['policies'];rows=[]
    for key in policy:
        for eps in [1.,4.]:
            block=1 if key=='traffic_la' and eps==4 else 0
            tag=f'{key}_101_0_{block}_{eps}';inp=packet(OLD/f'external/target_packets/{tag}.npz')
            original=packet(OLD/f'external/target_results/{tag}.npz');cf=policy[key][str(eps)]['our']
            scene=read(OLD/'contract.json')['datasets'][key]['source_scene']
            pred,diag=fit(inp,scene,eps,cf);lo,hi,center,scale=envelope(inp)
            final=mix(original['Base'],pred,cf['weight'],inp)
            poison=dict(inp,truth=np.full_like(original['truth'],1e100),activity=np.ones(2048))
            pp,_=fit(poison,scene,eps,cf);assert np.array_equal(pp,pred)
            row=dict(dataset=key,eps=eps,case=tag,legacy_auxiliary=metrics(original['auxiliary'],original['truth']),
                fixed_weight_repair=metrics(final,original['truth']),repaired_auxiliary=metrics(pred,original['truth']),
                target_metadata_exclusion=True,all_inside_public_envelope=bool(np.all(final>=lo)&np.all(final<=hi)),
                envelope_min=float(lo.min()),envelope_max=float(hi.max()),diagnostic=diag)
            if key=='traffic_la' and eps==4:
                z=u.design({k:inp[k] for k in u.ALLOWLIST},eps);w,completion=make_window(z,4,cf,eps,lo,hi,.25,True)
                assert completion['nullity']==2 and completion['nullspace_prior_minimum']>0
                x=(lo.reshape(-1,8)[4]+hi.reshape(-1,8)[4])/2
                x=(x-z['mu'].reshape(-1,8)[4])/z['R'].ravel()[4]
                val,g=e.smooth(w,x);h=1e-6
                num=np.array([(e.smooth(w,x+h*np.eye(8)[j])[0]-e.smooth(w,x-h*np.eye(8)[j])[0])/(2*h) for j in range(8)])
                assert np.max(abs(num-g))<1e-7
                # Raising the irrelevant engineering upper bound cannot restore runaway.
                wide=dict(inp,hi=inp['hi']+1e9);wide_pred,_=fit(wide,scene,eps,cf)
                assert np.max(abs(wide_pred-pred))<1e-8
                # Exercise the actual feasible fallback, not an untested assertion.
                solver=core.minimize
                def fail(*args,**kwargs):raise RuntimeError('injected numerical solver failure')
                core.minimize=fail
                try:fallback,_=fit(inp,scene,eps,cf)
                finally:core.minimize=solver
                assert np.isfinite(fallback).all() and np.all(fallback>=lo) and np.all(fallback<=hi)
                row.update(gradient_max_error=float(np.max(abs(num-g))),upper_bound_expansion_max_difference=float(np.max(abs(wide_pred-pred))),
                    forced_solver_failure_finite_and_feasible=True,completion=completion)
                np.savez_compressed(OUT/'diagnostic_case.npz',truth=original['truth'],Base=original['Base'],
                    legacy_auxiliary=original['auxiliary'],legacy_our=original['our'],repaired_auxiliary=pred,
                    fixed_weight_repair=final,lower=lo,upper=hi,public_center=center)
            rows.append(row)
            print('PREFLIGHT',key,eps,'old',metrics(original['our'],original['truth'])['rmse'],
                'repair frozen weight',metrics(final,original['truth'])['rmse'],flush=True)
    save(OUT/'preflight.json',dict(status='PASS',checks=rows,scope='Exposed diagnostic cases and numerical invariants; not independent utility evidence.'))

if __name__=='__main__':run()
