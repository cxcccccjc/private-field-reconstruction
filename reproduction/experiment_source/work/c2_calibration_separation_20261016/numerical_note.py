from experiment import *
assert not (OUT/'policies.json').exists()
save(OUT/'numerical_completion_note.json',dict(recorded_utc=stamp(),scope='Public grid only, before policy selection and target execution.',issue='Some tau=1 or tau=.3 boxed-trend candidates fail the original 2e-7 convex gap assertion by a small margin.',completion='After the original routine fails, solve the two-parameter affine limit and test it with the original full trend-objective LP certificate at the requested tau. Accept only if gap <=2e-7; otherwise fail. The affine limit is exact only when certified. No change to the statistical objective, grid, or acceptance tolerance.',manuscript_unchanged=True,script_sha=sha(Path(__file__).with_name('experiment.py'))))
ca=['beijing',211,7,4.]
pk,base,y=rt.get_public('original',ca)
pred,diag=sv.fit(ca[0],pk,ca[-1],rt.r.t.METHOD,dict(id='tau_1',tau=1.))
print('RECOVERIES',NUMERICAL_RECOVERIES,flush=True)
