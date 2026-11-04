from core import *
import core,deployment

def run():
    rows=[]
    for key in ['air_italy','traffic_la','co2_room']:
        for ep in [1.,4.]:
            ca=f'{key}_101_0_0_{ep}'
            inp=packet(OLD/f'external/target_packets/{ca}.npz');old=packet(OLD/f'external/target_results/{ca}.npz')
            ref=packet(OUT/f'external/target/{ca}.npz')['our'];pol=read(OUT/'external/policies.json')['policies'][key][str(ep)]
            scene=read(OLD/'contract.json')['datasets'][key]['source_scene']
            actual,diag=deployment.predict(inp,scene,ep,pol,old['Base']);assert np.array_equal(actual,ref)
            before=core.fit
            def broken(*a,**k):raise RuntimeError('Injected full auxiliary failure')
            core.fit=broken
            try:
                for value in [np.nan,np.inf,-np.inf,1e100]:
                    pred,diag=deployment.predict(inp,scene,ep,pol,np.full_like(old['Base'],value))
                    lo,hi,_,_=envelope(inp);assert np.isfinite(pred).all() and np.all(pred>=lo) and np.all(pred<=hi)
            finally:core.fit=before
            rows.append(dict(dataset=key,eps=ep,normal_prediction_max_difference=float(abs(actual-ref).max()),
                four_base_failures_and_auxiliary_failure_pass=True))
    bad=dict(inp,centers=inp['centers']+1.)
    try:deployment.predict(bad,scene,ep,pol,old['Base'])
    except AssertionError:pass
    else:raise AssertionError('Malformed public context was accepted')
    save(OUT/'deployment_validation.json',dict(status='PASS',checks=rows,malformed_input_rejected=True,
        scope='Exact parity on six valid target cases; 24 simultaneous Base/auxiliary failure injections. No policy or core changes.'))
    print('DEPLOYMENT PASS',flush=True)

if __name__=='__main__':run()
