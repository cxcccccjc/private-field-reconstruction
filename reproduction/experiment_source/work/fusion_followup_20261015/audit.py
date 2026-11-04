from followup_common import *
import pandas as pd
def main():
    fc=frozen();errors=[];checks=[];maxdelta=0.;total=0
    for family,expected in [('transfer',480),('strong_fresh',1368),('paper_suite',2820),('components',360),('scaling',480),('adaptive_attack',36)]:
        paths=list((OUT/family/'results').glob('*.json'));assert len(paths)==expected,(family,len(paths),expected)
        for path in paths:
            zz=read(path);a=packet(path.with_suffix('.npz'));truth=a['truth'];assert np.isfinite(truth).all()
            if family=='adaptive_attack':
                entries=[(f'{dr}_{name}',v) for dr,vals in zz['metrics'].items() for name,v in vals.items()]
                for trace in zz['traces'].values():
                    assert not trace['reference_truth_access'] and not trace['honest_raw_access']
                    assert trace['ledger']['record_totals_preserved'] and trace['ledger']['legal_alphabet']==10
            else:entries=list(zz['metrics'].items())
            for name,met in entries:
                pred=a[name];assert pred.shape==truth.shape and np.isfinite(pred).all()
                again=metrics(pred,truth)
                for k in ['rmse','mae','mse']:
                    delta=abs(again[k]-met[k]);maxdelta=max(maxdelta,delta);assert delta<1e-10,(path,name,k,delta)
            if family in ['transfer','scaling']:
                sc=zz['case'][0] if family=='scaling' else 'beijing';eps=float(zz['condition']['eps'] if family=='scaling' else zz['case'][-1]);weight=fc['policies'][sc][str(eps)]['weight']
            elif family=='paper_suite':weight=zz['policy']['weight']
            elif family=='components':weight=zz['weight']
            else:weight=None
            if weight is not None:assert 0<=weight<=1 and np.max(abs(a['our']-(a['original']+weight*(a['auxiliary']-a['original']))))<1e-10
            total+=1
        checks.append(dict(family=family,cases=len(paths),metrics_recomputed=True))
    # Explicit target exclusion in the public inference adapter; verify unchanged
    # public/report input arrays rather than pretending to prove privacy empirically.
    for sc in r.SCENES:
        z=packet(HOUR/f'packets/{sc}_101_0_0_0.npz');poison=dict(z,truth=np.full_like(z['truth'],1e20),true_activity=np.array(-1))
        clean={k:z[k] for k in u.ALLOWLIST};bad={k:poison[k] for k in u.ALLOWLIST}
        assert all(np.array_equal(clean[k],bad[k]) for k in clean)
    pol=read(OUT/'calibration/policies.json')['policies']
    for sc in r.SCENES:
        for ep in ['1.0','4.0']:assert pol[sc][ep]==fc['policies'][sc][ep]
    protected={**fc['sources'],**fc['preserved_manuscript']}
    for rel,expected in protected.items():assert r.sha(ROOT/rel)==expected,rel
    suite=read(OUT/'paper_suite/contract.json')
    for job in suite['cases']:
        for field in ['packet','prediction']:assert r.sha(ROOT/job[field])==job[field+'_sha'],job[field]
    # Check budget extension adapter agrees exactly with the same public fits
    # used for selection; target fields never enter this recomputation.
    from calibrate import fit_candidate
    adapter=[]
    for sc in r.SCENES:
        for ep in [.5,2.]:
            key=f'{sc}_211_0_{ep}';pk=packet(OUT/f'calibration/packets/{key}.npz');stored=packet(OUT/f'calibration/results/{key}.npz');c=pol[sc][str(ep)]
            pred,diag=fit_candidate(sc,{k:pk[k] for k in u.ALLOWLIST+['pvar']},ep,c['partner'],c['config'])
            delta=float(np.max(abs(pred-stored[c['partner']])));assert delta<1e-10
            adapter.append(dict(scene=sc,eps=ep,partner=c['partner'],max_difference=delta))
    from components import alteration
    z=packet(HOUR/'packets/beijing_101_0_0_0.npz');z['views']=np.array([0,0]);eps=4.
    with alteration('same_partition'):
        design=u.design({k:z[k] for k in u.ALLOWLIST},eps);w=e.make_window(design,0,dict(loss='nll',eta=0.,frame='residual',tau=.001),eps)
        x0=np.array([-.3,.7,1.3,.2,-1.2,-.9,.5,.6]);probs,jac=e.exact_law(x0,w['a'],w['weights'],eps)
        R=float(design['R'][0,0]);mu=z['mu'][0:1,0:1];field=mu+R*x0
        torchprob=t.m.law(p.torch.tensor(field@t.m.IP.T),p.torch.tensor(mu@t.m.IP.T),p.torch.tensor(z['rad'][0:1,0:1]),
            p.torch.tensor(z['centers'][0:1,0:1]),p.torch.tensor(design['clock'][0:1,0:1,:,1:]),eps,[0,0]).detach().numpy().ravel()
        lawgap=float(np.max(abs(probs-torchprob)));assert lawgap<1e-10
    # No extra upload is introduced by the second server fit.
    cc=pd.read_csv(OUT/'cost/declared_phone_link_simulation.csv')
    a=cc[cc.method=='our'].drop(columns='method').reset_index(drop=True);b=cc[cc.method=='original'].drop(columns='method').reset_index(drop=True)
    assert a.equals(b) and read(OUT/'cost/complete.json')['after_other_python_processes']==[]
    findings=[dict(claim='Mean episode-NRMSE gain on registered eighteen cells',status='supported, conditional on the studied temporal distribution'),
        dict(claim='Transfer to the eight additional same-city stations',status='supported for evaluated station groups; not unexposed or independent-city replication'),
        dict(claim='Best strong control in all conditions',status='not supported: three of six fresh comparison cells lead'),
        dict(claim='Uniform risk, online-prefix, or poisoning improvement',status='not supported: explicit adverse cases retained'),
        dict(claim='Unchanged event-LDP and client communication',status='supported by same released reports and public postprocessing; simulation is not a mobile deployment'),
        dict(claim='Global optimum for nonlinear auxiliary fitting',status='not claimed; numerical sensitivity preserves mean performance conclusion')]
    amendments=[dict(script='paper_suite.py',change='Dispatch newly selected GLS/Scalar-D10 via correct backend after initial missing-key errors; no saved result, candidate or weight changed.'),
        dict(script='cost.py',change='Tightened timing helper allowlist before any timing execution; no reference field enters fitting.')]
    save(OUT/'integrity_audit.json',dict(created_utc=stamp(),numeric_status='PASS',scientific_review='Not an independent peer review or acceptance score.',
        checked_evaluation_cases=total,by_family=checks,max_metric_discrepancy=maxdelta,source_packet_and_original_result_hashes_preserved=True,
        frozen_endpoint_policies_unchanged=True,original_manuscript_and_frozen_implementation_preserved=True,protected_file_count=len(protected),
        target_exclusion_allowlist_checks=True,new_budget_adapter_checks=adapter,duplicate_partition_exact_law_max_difference=lawgap,
        communication_simulation_exact_equality=True,claim_evidence=findings,implementation_amendments=amendments,
        final_code_hashes={str(x.relative_to(ROOT)):r.sha(x) for x in Path(__file__).parent.glob('*.py')}))
    print('AUDIT PASS',total,'evaluation cases; maximum metric difference',maxdelta,flush=True)
if __name__=='__main__':main()
