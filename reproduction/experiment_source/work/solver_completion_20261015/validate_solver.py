from runtime import *
import importlib.util
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)

rows=[]
for phase,case in [('fresh',['indoor_co2',101,0,5,1.0])]+[('original',public_cases('original')[i]) for i in [0,32,64]]:
    if phase=='fresh':pk,base,y,refs,ep=get_target(phase,case)
    else:pk,base,y=get_public(phase,case);ep=case[-1]
    sc=scene(phase,case[0]);choice=bank(phase,case[0],ep)['GLS'];z=clean_input(pk)
    pv=np.maximum(.03,np.mean(z['errors']**2,axis=(0,3)))
    pred,diag=sv.solve_gls(sc,z,ep,choice)
    old,ref,refdiag=s.gls_refined(sc,z,ep,choice)
    row=dict(phase=phase,case=case,pvar_difference=float(abs(z['pvar']-pv).max()),choice=choice,
        output_difference=float(abs(pred-ref).max()),old=metrics(old,y),new=metrics(pred,y),diagnostic=diag)
    rows.append(row);print(json.dumps(row,default=p.json_default),flush=True)
save(OUT/'validation/solver_check.json',rows)
