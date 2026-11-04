"""Isolated incremental server cost; run after all parallel experiment workers exit."""
from runtime import *
import platform
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)
rows=[]
for ph in ['original','external','fresh']:
    for key in dict.fromkeys(ca[0] for ca in public_cases(ph)):
        for ep in [1.,4.]:
            ca=next(ca for ca in public_cases(ph) if ca[0]==key and ca[-1]==ep);pk,base,_=get_public(ph,ca);z=clean_input(pk);sc=scene(ph,key)
            pol=read(OUT/'policies.json')['policies'][ph][key][str(ep)]
            for method in ['our-completed','GLS','Scalar-D10']:
                for rep in range(4):
                    beg=time.perf_counter()
                    if method=='our-completed':
                        cf=pol['primary'];aux,_=sv.fit(sc,z,ep,cf['partner'],cf['config']);out=mix(base,aux,cf['weight'],z)
                    elif method=='GLS':out,_=sv.solve_gls(sc,z,ep,pol['GLS']['config'])
                    else:out,_=c.scalar(z,ep,pol['Scalar-D10']['config'],'Scalar-D10');out=bounded(out,z)
                    elapsed=time.perf_counter()-beg
                    assert np.isfinite(out).all()
                    if rep:rows.append(dict(phase=ph,dataset=key,eps=ep,method=method,repetition=rep,seconds=elapsed))
            print('TIMING',ph,key,ep,flush=True)
df=pd.DataFrame(rows);dest=OUT/'analysis';df.to_csv(dest/'isolated_timing_runs.csv',index=False)
df.groupby(['phase','dataset','eps','method'],as_index=False).seconds.agg(['median','min','max']).to_csv(dest/'isolated_timing_summary.csv',index=False)
save(dest/'timing_scope.json',dict(trials=len(rows),warmups=54,python=platform.python_version(),platform=platform.platform(),cpu=platform.processor(),logical_processors=os.cpu_count(),torch_threads=torch.get_num_threads(),scope='our time is auxiliary computation + mixture after a frozen Base; GLS/Scalar are standalone controls. No disk IO/public tuning. Parallel fitting workers finished before measurement. No claim of measured phone radio energy.',communication_change=dict(extra_private_reports=0,extra_privacy_budget=0,extra_uplink_payload_bits=0,alphabet=10,logical_bits_per_event=4)))
