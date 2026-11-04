from runtime import *
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)
case=['indoor_co2',101,0,5,1.0];pk,base,y,_,ep=get_target('fresh',case);cfg=bank('fresh',case[0],ep)['GLS']
prediction,diag=sv.solve_gls('occupancy',pk,ep,cfg)
poison=dict(pk,truth=np.full_like(y,np.nan),individual_events=np.full(5,np.nan),unpaid_private_context='forbidden')
check,cd=sv.solve_gls('occupancy',poison,ep,cfg)
assert np.array_equal(prediction,check)
old=sv.minimize
def fail(*args,**kwargs):raise FloatingPointError('Deliberate optimizer failure for safeguard verification')
try:
    sv.minimize=fail;fallback,fd=sv.solve_gls('occupancy',pk,ep,cfg)
finally:sv.minimize=old
assert fd['origin'].startswith('initial_') and fd['objective']<=fd['initial_min_objective']+1e-8
assert np.isfinite(fallback).all()
bad=dict(pk);bad['mu']=np.full_like(pk['mu'],np.nan)
try:sv.solve_gls('occupancy',bad,ep,cfg)
except ValueError:reject=True
else:reject=False
assert reject
save(OUT/'validation/safeguards.json',dict(case=case,nonallowlisted_truth_ignored_exactly=True,nonfinite_public_input_rejected=True,
    forced_optimizer_failure=dict(prediction_metrics=metrics(fallback,y),diagnostic=fd),
    normal_prediction_metrics=metrics(prediction,y),interpretation='Fault-injection test of finite-start retention. This is not a target-tuned new method or an empirical privacy guarantee.'))
print('SAFEGUARDS PASS',metrics(fallback,y),fd['origin'])
