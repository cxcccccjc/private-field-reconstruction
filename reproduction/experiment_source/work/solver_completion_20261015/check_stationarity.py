"""Inspect large mapped-gradient flags without modifying frozen predictions."""
from runtime import *
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)
df=pd.read_csv(OUT/'analysis/gls_numerical_diagnostics.csv');flags=df[df.normalized_gradient>1e-6]
chosen=flags.sort_values('normalized_gradient').groupby('dataset',as_index=False).tail(1);records=[]
for _,row in chosen.iterrows():
    ph=row.phase;key=row.dataset;ep=float(row.eps)
    ca=[key,int(row.predictor),int(row.block),r.WORLD_NAMES.index(row.condition)] if ph=='original' else [key,int(row.predictor),int(row['repeat']),int(row.block),ep]
    pk,_,_,_,_=get_target(ph,ca);cf=next(x for x in c.candidates(scene(ph,key),'GLS') if x['id']==row.method.split(':',1)[1]);capture=[];original=sv.minimize
    def trace(fun,x0,*args,**kwargs):
        result=original(fun,x0,*args,**kwargs);capture.append((fun,np.array(x0),result.x.copy(),kwargs.get('bounds')));return result
    try:sv.minimize=trace;_,dg=sv.solve_gls(scene(ph,key),pk,ep,cf)
    finally:sv.minimize=original
    fun=capture[0][0];bounds=capture[0][3]
    def project(x):
        if bounds is None:return x
        lo,hi=np.asarray(bounds).T;return np.clip(x,lo,hi)
    candidates=[x for _,a,b,_ in capture for x in [a,b]];x=min(candidates,key=lambda x:fun(x)[0]);value,grad=fun(x)
    directions=list(np.eye(len(x)))+[-a for a in np.eye(len(x))]
    if np.linalg.norm(grad)>0:directions.append(-grad/np.linalg.norm(grad))
    checks=[]
    for h in [1e-6,1e-4]:
        h*=max(1.,float(abs(x).max()));best=value
        for dr in directions:best=min(best,fun(project(x+h*dr))[0])
        checks.append(dict(step=h,best_probe_objective=best,objective_decrease=value-best,relative_decrease=(value-best)/max(1,abs(value))))
    records.append(dict(case=ca,phase=ph,configuration=cf,objective=value,normalized_gradient=dg['normalized_gradient'],directions=len(directions),checks=checks))
    print('STATIONARITY',key,checks,flush=True)
save(OUT/'validation/stationarity_probe.json',dict(records=records,note='Worst gradient-flag case per source. Coordinate and negative-gradient probes at two stated scales, with projection when needed. Diagnostic only: no proof of stationarity or global optimality and no replacement of frozen predictions. Clipping makes the objective nonsmooth.'))
