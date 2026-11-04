"""Valid-histogram numerical stress, not an empirical accuracy benchmark."""
from runtime import *
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)
records=[]
for ph,key in [('external','air_italy'),('external','traffic_la'),('fresh','indoor_co2')]:
    sc=scene(ph,key)
    for ep in [1.,4.]:
        ca=next(ca for ca in public_cases(ph) if ca[0]==key and ca[-1]==ep)
        pk,base,_=get_public(ph,ca);z0=clean_input(pk);pol=read(OUT/'policies.json')['policies'][ph][key][str(ep)]
        for center in ['original','physical_upper']:
            for pattern in ['uniform','positive_active','null_state']:
                z={n:v.copy() for n,v in z0.items()}
                if center=='physical_upper':
                    mu=np.broadcast_to(z['hi'][:,None,None],z['mu'].shape).copy();delta=mu-z['mu']
                    z['mu']=mu;z['centers']+= (delta@m.IP.T)[:,:,None,:]
                counts=np.zeros_like(z['counts'])
                for idx in np.ndindex(counts.shape[:-1]):
                    nn=int(z['ng'][idx[-1]])
                    if pattern=='uniform':counts[idx]=nn//10;counts[idx][:nn%10]+=1
                    else:counts[idx+(0 if pattern=='positive_active' else 8,)]=nn
                z['counts']=counts
                for method,rule in [('GLS',dict(partner='GLS',config=pol['GLS']['config'])),('our-completed',pol['primary'])]:
                    out,dg=sv.fit(sc,z,ep,rule['partner'],rule['config'])
                    if method=='our-completed':out=mix(base,out,rule['weight'],z)
                    finite=bool(np.isfinite(out).all());bad=int(((out<z['lo'][:,None,None])|(out>z['hi'][:,None,None])).sum())
                    assert finite and bad==0
                    records.append(dict(phase=ph,dataset=key,eps=ep,center=center,pattern=pattern,method=method,finite=finite,physical_violations=bad,diagnostic=dg))
                    print('STRESS',key,ep,center,pattern,method,flush=True)
save(OUT/'validation/stress.json',dict(created_utc=stamp(),cases=len(records),records=records,
    interpretation='Valid report histogram stress. Counts are deliberately artificial; tests numerical finiteness, physical bounds and start-objective safeguards only. It does not establish robustness accuracy or global optimality.'))
