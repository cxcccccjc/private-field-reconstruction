from supplement_runtime import *
import argparse

def freeze_paper():
    dst=OUT/'preserved_manuscript.json'
    if dst.exists():return
    paper=ROOT/'outputs/current_manuscript'
    paths=[paper/n for n in ['main.pdf','appendix.pdf','main.tex','appendix.tex']]
    save(dst,{str(p.relative_to(ROOT)):sha(p) for p in paths})

def verify():
    ec=read(OUT/'external/execution_contract.json');pol=read(OUT/'external/policies.json')
    gc=read(OUT/'external/gls_refit_policies.json');opened=read(OUT/'external/target_contexts_created.json')
    assert pol['frozen_utc']<=opened['created_utc'] and gc['frozen_utc']<=opened['created_utc']
    assert len(ec['public_cases'])==176 and len(ec['target_cases'])==480
    for rel,h in pol['model_assets'].items():assert sha(ROOT/rel)==h
    for rel,h in pol['public_result_hashes'].items():assert sha(ROOT/rel)==h
    for rel,h in ec['source_hashes'].items():assert sha(ROOT/rel)==h,(rel,'source changed')
    methods=None;maximum_error=0.
    for case in ec['target_cases']:
        tag='_'.join(map(str,case));z=read(OUT/f'external/target_results/{tag}.json')
        assert z['case']==case and z['policy_sha']==sha(OUT/'external/policies.json')
        arr=packet(OUT/f'external/target_results/{tag}.npz');pk=packet(OUT/f'external/target_packets/{tag}.npz')
        assert 'truth' not in pk and not ({'A','u','y','bad','honest_active'}&set(pk))
        assert pk['counts'].shape[-2:]==(2,10) and np.all(pk['counts'].sum(-1)==1024)
        assert np.all(pk['counts6'].sum(-1)==2048)
        if methods is None:methods=set(z['metrics'])
        assert set(z['metrics'])==methods
        for name,metric in z['metrics'].items():
            got=metrics(arr[name],arr['truth'],pk['std'])
            err=max(abs(got[k]-metric[k]) for k in got);maximum_error=max(maximum_error,err);assert err<1e-10
        a=read(OUT/f'external/gls_reselected/{tag}.json');b=packet(OUT/f'external/gls_reselected/{tag}.npz')
        assert a['policy_sha']==sha(OUT/'external/gls_refit_policies.json')
        assert abs(metrics(b['prediction'],arr['truth'])['rmse']-a['metrics']['rmse'])<1e-10
    df=pd.read_csv(OUT/'external/analysis/case_metrics.csv');assert len(df)==480*13
    assert len(list((OUT/'old_gls/results').glob('*.json')))==480
    for rel,h in read(OUT/'preserved_manuscript.json').items():assert sha(ROOT/rel)==h
    save(OUT/'verification.json',dict(completed_utc=stamp(),status='PASS',public_cases=176,new_target_inputs=480,
        old_gls_inputs=480,new_methods_per_input=13,metric_recomputation_max_difference=maximum_error,
        public_and_model_freeze_hashes_match=True,source_dependencies_unchanged=True,manuscript_and_appendix_unchanged=True,
        private_event_metadata_absent_from_packets=True,policies_frozen_before_target_predictions=True,
        scope='Numerical/interface/provenance checks, not a new independent scientific review or an acceptance score.'))
    print('VERIFICATION PASS',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');a=ap.parse_args()
    if a.mode=='freeze':freeze_paper()
    else:verify()
