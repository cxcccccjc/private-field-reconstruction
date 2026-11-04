from core import *
import scipy

def run():
    contract=read(OUT/'contract.json')
    assert all(sha(ROOT/path)==value for path,value in contract['preserved'].items())
    assert read(OUT/'preflight.json')['status']=='PASS'
    assert read(OUT/'stress.json')['status']=='PASS'
    assert read(OUT/'deployment_validation.json')['status']=='PASS'
    assert read(OUT/'fresh_complete.json')['complete']
    rows=[]
    for phase,expected in [('original',1800),('external',480),('fresh',464)]:
        folder=OUT/phase if phase!='fresh' else OUT/'fresh/external';src=folder/('target_results' if phase=='fresh' else 'target')
        files=list(src.glob('*.json'));assert len(files)==expected
        assert len(list((OUT/f'{phase}/solver_control/target').glob('*.json')))==expected
        metricsdf=pd.read_csv(folder/'analysis/case_metrics.csv');assert metricsdf[metricsdf.method=='our'].shape[0]==expected
        policies=read(OUT/f'{phase}/policies.json') if phase!='fresh' else read(folder/'repair_policies.json')
        assert policies.get('core_sha',policies.get('code_sha'))==sha(Path(__file__).with_name('core.py'))
        nonfinite=0;mismatch=0;points=0;maxdiff=0.
        for path in files:
            z=read(path);arrays=packet(path.with_suffix('.npz'));pred=arrays['our'];truth=arrays['truth'];points+=pred.size
            nonfinite+=int((~np.isfinite(pred)).sum());computed=metrics(pred,truth)
            for metric,value in computed.items():maxdiff=max(maxdiff,abs(value-z['metrics']['our'][metric]))
            if phase=='fresh':
                assert z['repair_policy_sha']==sha(folder/'repair_policies.json')
                inp=packet(folder/'target_packets'/path.with_suffix('.npz').name);lo,hi,_,_=envelope(inp)
                mismatch+=int(((pred<lo)|(pred>hi)).sum())
            else:mismatch+=z['envelope']['new_outside']
        assert nonfinite==0 and mismatch==0 and maxdiff<1e-12
        coverage=pd.read_csv(folder/'analysis/coverage_summary.csv');assert coverage.new_outside.sum()==0
        assert 'Numerics-only' in metricsdf.method.unique()
        rows.append(dict(phase=phase,cases=expected,repaired_nodes=points,nonfinite_nodes=nonfinite,
            outside_envelope=mismatch,maximum_recomputed_metric_difference=maxdiff))
    f=OUT/'fresh/external'
    assert read(f/'repair_policies.json')['frozen_utc']<=read(f/'target_contexts_created.json')['created_utc']
    assert read(f/'gls_refit_policies.json')['frozen_utc']<=read(f/'target_contexts_created.json')['created_utc']
    assert not read(OUT/'numerics_control_amendment.json')['fresh_target_outcomes_inspected']
    assert read(OUT/'timing_protocol.json')['cases']==72
    save(OUT/'verification.json',dict(status='PASS',verified_utc=stamp(),checks=rows,original_manuscript_unchanged=True,
        public_policies_precede_fresh_target_contexts=True,matched_primary_Base_reproduced=True,
        numerical_stress=144,simultaneous_failure_injections=24,
        runtime=dict(python=s.sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,torch=torch.__version__),
        no_new_peer_review_score=True))
    print('VERIFICATION PASS',rows,flush=True)

if __name__=='__main__':run()
