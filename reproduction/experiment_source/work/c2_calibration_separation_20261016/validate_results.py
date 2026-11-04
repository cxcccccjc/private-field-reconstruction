"""Independent direct metric recomputation and a matched solver smoke check."""
from experiment import *
ct=assert_frozen();pol=read(OUT/'policies.json')['policies'];maxdiff=0.;metrics_checked=0
for ca in ct['target_cases']:
    tag=rt.r.label(ca);v=rt.packet(OUT/f'target/{tag}.npz');log=read(OUT/f'target/{tag}.json')
    y=v['truth']
    for row in log['metrics']:
        e=v[row['method']]-y
        direct={'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(abs(e))),'mse':float(np.mean(e**2))}
        diff=max(abs(direct[k]-row[k]) for k in direct);maxdiff=max(maxdiff,diff);assert diff<1e-12;metrics_checked+=3
checks=[]
for sc in SCENES:
    for wi in range(6):
        ca=[sc,101,0,wi];tag=rt.r.label(ca);pk,base,y,refs,ep=rt.get_target('original',ca);pp=pol[sc][str(ep)]['split_4_4']
        aux,diag=sv.fit(sc,pk,ep,pp['family'],pp['config']);pred=rt.mix(base,aux,pp['weight'],pk)
        cached=rt.packet(OUT/f'target/{tag}.npz')['split_4_4'];gap=float(np.max(abs(pred-cached)))
        assert gap<1e-11;checks.append(dict(case=tag,max_abs_difference=gap))
recoveries=[x for p in (OUT/'public').glob('*.json') for x in read(p).get('numerical_recoveries',[])]
assert all(x['gap']<=2e-7 for x in recoveries)
assert all(sha(ROOT/p)==h for p,h in ct['protected'].items())
save(OUT/'direct_validation.json',dict(metrics_checked=metrics_checked,max_metric_difference=maxdiff,solver_checks=checks,numerically_completed_trend_windows=len(recoveries),maximum_certified_trend_gap=max([x['gap'] for x in recoveries] or [0]),protected_unchanged=True))
print('VALIDATED',metrics_checked,'metrics;',len(checks),'solver replays;',len(recoveries),'certified numerical completions',flush=True)
