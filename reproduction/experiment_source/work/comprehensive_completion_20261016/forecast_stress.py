"""Frozen-rule public forecast shifts; no policy uses shifted target outcomes."""
from completion_env import *
import argparse,traceback
import external as ex
from experiment_io import query_times
CACHE={}
CONDITIONS=['clean','bias-positive','bias-negative','drift','reversal','upper-touch','valid-upper-peak']

def source(sc):
    if sc not in CACHE:
        dd=p.scene_data(sc);errs=[]
        for st in range(dd['te']+8,(dd['te']+dd['ve'])//2-8,8):
            tr=dd['y'][st:st+8].transpose(1,0,2);mu=persist_field(dd,st,tr.shape);errs.append(tr-mu)
        er=np.asarray(errs)
        CACHE[sc]=(dd,dict(errors=er,R=np.maximum(.15,np.quantile(abs(er),.9,axis=(0,3))),pvar=np.maximum(.03,np.mean(er**2,axis=(0,3)))))
    return CACHE[sc]

def register():
    dst=OUT/'forecast_stress/contract.json'
    if dst.exists():return
    public=rt.public_cases('original')
    blocks=[0,7,15,22,30,37]
    jobs=[[sc,101,0,b,ep,co] for sc in r.SCENES for b in blocks for ep in [1.,4.] for co in CONDITIONS]
    save(dst,dict(time=stamp(),public_cases=public,jobs=jobs,conditions=CONDITIONS,
        source='Existing 38 confirmation blocks; controlled mechanism stress, not independent environmental evidence.',
        primary_method='Same final source-scene family/configuration. Conditional context replacement before encoding; preceding public persistence error moments and mixture refit. No target-derived thresholds.',
        shifts={'bias-positive':'+2 original radii','bias-negative':'-2 original radii','drift':'linear 0 to +3 original radii through episode',
                'reversal':'reflect public trajectory about its public episode mean','upper-touch':'replace last forecast node by the existing physical upper bound',
                'valid-upper-peak':'Synthetic diagnostic: true field is a prescribed near-upper-bound sinusoid and public predictor is exact; its peak touches the legitimate bound. Last pre-episode public value remains historical. Tests false triggering, not real-world prevalence.'},
        comparisons=['our','TIME-DMF','TTDI','PCKV-GRR+prior','GLS','Scalar-D10','Public persistence'],
        mechanism_controls=['No context fallback','Output persistence gate','Auxiliary output gate'],
        author_fairness='Normal source-selected residual author policies, 1500 epochs. Fallback-mode raw/calibrated public bases independently selected on the same public cases; PCKV selects 4/7 cells; GLS/Scalar original grids. Every altered-context method receives matched newly encoded events.',
        rule_freeze='All shifts/blocks fixed before target execution. Later changes must start a new declared development version.',
        inference='Only public context and private aggregate counts. Target and event saturation evaluation kept separate.',code_sha=sha(Path(__file__))))

def make_public(ca):
    sc,se,b,ep=ca;dd,cal=source(sc);old,_,tr=rt.get_public('original',ca);wi=0 if ep==4 else 3
    es,cs,fs=se+b*23+wi*101,se+b*41+wi*301,se
    w=dict(N=2048,eps=ep,rho=.6,alpha=0.,attack='positive')
    rec=p.draw_records(tr,old['mu'],dd,w,es);mu=persist_field(dd,int(old['start']),old['mu'].shape)
    pk,_=p.GENERALIZED_ENCODE(rec,mu,dd,cal['R'],w,cs,'comp','residual')
    pk.update(mu=mu,errors=cal['errors'],pvar=cal['pvar'],lo=dd['lo'],hi=dd['hi'],std=dd['std'],start=old['start'])
    return dd,pk,tr,rec,w,cs,fs

def public_job(ca):
    dst=OUT/f'forecast_stress/public/{r.label(ca)}.json'
    if dst.exists():return
    sc,se,b,ep=ca;dd,pk,tr,rec,w,cs,fs=make_public(ca);z=complete_input(sc,pk);t0=time.perf_counter()
    vals={'truth':tr};diags={};vals['Base'],diags['Base']=rt.s.base_fit(sc,pk,ep,fs)
    old=rules()[sc][str(ep)]['primary'];vals['Auxiliary'],diags['Auxiliary']=sv.fit(sc,z,ep,old['partner'],old['config'])
    for cf in c.candidates(sc,'GLS'):
        name='GLS:'+cf['id'];vals[name],diags[name]=sv.solve_gls(sc,z,ep,cf)
    for cf in c.candidates(sc,'Scalar-D10'):
        vv,_=c.scalar(z,ep,cf,'Scalar-D10');vals['Scalar:'+cf['id']]=rt.bounded(vv,z)
    grids={}
    for method in ['TIME-DMF','TTDI']:
        grids[method]=ex.author_configs(sc,ep,method)
        for cf in grids[method]:
            name=method+':'+cf['id'];pred,_=ex.predict_author(method,pk['counts'],pk['mu'],pk['rad'],pk['centers'],ep,list(pk['views']),pk['errors'],cf,seed=fs,times=query_times(dd,int(pk['start'])))
            vals[name]=rt.bounded(pred,z)
    pc=rt.s.d.encode(rec,pk['mu'],pk['rad'][:,:,0],ep,cs,bins=4);vals['PCKV4']=rt.bounded(ex.pckv4(pc,pk['mu'],pk['rad'][:,:,0],ep),z)
    pc=ex.encode_pckv_all(rec,pk['mu'],dd,pk['rad'][:,:,0],w,cs,centered=True);vals['PCKV7']=rt.bounded(ex.decode_pckv_author(pc,pk['mu'],pk['rad'][:,:,0],ep),z)
    arrays(dst.with_suffix('.npz'),**vals);arrays(OUT/f'forecast_stress/public_packets/{r.label(ca)}.npz',**pk)
    save(dst,dict(case=ca,metrics={n:metrics(v,tr) for n,v in vals.items() if n!='truth'},author_grids=grids,diagnostics=diags,seconds=time.perf_counter()-t0))

def select():
    ct=read(OUT/'forecast_stress/contract.json');pol={}
    for sc in r.SCENES:
        pol[sc]={}
        for ep in [1.,4.]:
            cs=[x for x in ct['public_cases'] if x[0]==sc and x[-1]==ep];vs=[packet(OUT/f'forecast_stress/public/{r.label(x)}.npz') for x in cs]
            raw=[read(OUT/f'forecast_stress/public/{r.label(x)}.json') for x in cs];z=copy.deepcopy(rules()[sc][str(ep)])
            z['primary'].update(rt.choose_weight([v['Base'] for v in vs],[v['Auxiliary'] for v in vs],[v['truth'] for v in vs]))
            for name,pre in [('GLS','GLS:'),('Scalar-D10','Scalar:')]:
                cf=min(c.candidates(sc,name),key=lambda cf:(np.mean([rr['metrics'][pre+cf['id']]['rmse'] for rr in raw]),cf['id']));z[name]=dict(config=cf)
            for name in ['TIME-DMF','TTDI']:
                z[name]=min(raw[0]['author_grids'][name],key=lambda cf:(np.mean([rr['metrics'][name+':'+cf['id']]['rmse'] for rr in raw]),cf['id']))
            z['PCKV']=min([4,7],key=lambda k:np.mean([rr['metrics']['PCKV'+str(k)]['rmse'] for rr in raw]));pol[sc][str(ep)]=z
    save(OUT/'forecast_stress/policies.json',dict(time=stamp(),policies=pol,public_only=True))

def shifted(pk,tr,condition):
    z=copy.deepcopy(pk);mu=z['mu'].copy();R=z['rad'][:,:,0,None]
    if condition=='bias-positive':mu+=2*R
    elif condition=='bias-negative':mu-=2*R
    elif condition=='drift':mu+=3*R*np.linspace(0,1,64).reshape(1,8,8)
    elif condition=='reversal':mu=2*mu.mean((1,2),keepdims=True)-mu
    elif condition=='upper-touch':mu[:,-1,-1]=z['hi']
    elif condition=='valid-upper-peak':
        shape=(1-np.cos(np.linspace(0,2*np.pi,64).reshape(1,8,8)))/2
        shape/=shape.max();tr=z['hi'][:,None,None]-2*R*(1-shape);mu=tr.copy()
    z['mu']=rt.bounded(mu,z)
    return z,tr

def base_and_ours(sc,pk,ep,rule,seed):
    bb,bd=rt.s.base_fit(sc,pk,ep,seed);preds,dg=solve(sc,pk,ep,rule,bb,controls=True)
    return preds,dict(Base=bd,auxiliary=dg)

def target_job(ca):
    dst=OUT/f'forecast_stress/target/{r.label(ca)}.json'
    if dst.exists():return
    sc,se,rep,b,ep,co=ca;wi=0 if ep==4 else 3;dd,cal=source(sc);ctx=packet(HOUR/f'packets/{sc}_{se}_{rep}_{b}_{wi}.npz')
    ctx,tr=shifted(ctx,ctx['truth'].copy(),co);w=read(HOUR/'contract.json')['worlds'][wi]
    es,cs,fs=[int(x) for x in np.random.SeedSequence([2026101602,r.SCENES.index(sc),b,int(ep)]).generate_state(3)]
    rec=p.draw_records(tr,ctx['mu'],dd,w,es);R=ctx['rad'][:,:,0]
    raw,off=p.GENERALIZED_ENCODE(rec,ctx['mu'],dd,R,w,cs,'comp','residual');raw.update({k:ctx[k] for k in ['mu','errors','pvar','lo','hi']});raw['std']=dd['std']
    flag=gate(raw);normal=rules()[sc][str(ep)];pers=persist_field(dd,int(ctx['start']),tr.shape);beg=time.perf_counter()
    pp,diags=base_and_ours(sc,raw,ep,normal,fs);preds={'No context fallback':pp['our'],'Output persistence gate':np.where(flag,pers,pp['our']),'Auxiliary output gate':np.where(flag,pp['Auxiliary'],pp['our'])}
    final=raw;new_off=off;rule=normal
    if flag.any():
        assert len(ctx['errors'])==len(cal['errors']),(sc,len(ctx['errors']),len(cal['errors']))
        mu=np.where(flag,pers,ctx['mu']);rr=np.where(flag[:,:,0],cal['R'],R)
        final,new_off=p.GENERALIZED_ENCODE(rec,mu,dd,rr,w,cs,'comp','residual')
        final.update(mu=mu,errors=np.where(flag[None],cal['errors'],ctx['errors']),pvar=np.where(flag[:,:,0],cal['pvar'],ctx['pvar']),lo=dd['lo'],hi=dd['hi'],std=dd['std'])
        fallback=read(OUT/'forecast_stress/policies.json')['policies'][sc][str(ep)]
        # Primary family/configuration is identical; only the public weight is conditional.
        fb,fd=base_and_ours(sc,final,ep,fallback,fs);healthy,hd=solve(sc,final,ep,normal,fb['Base'],controls=True)
        pp={n:np.where(flag,fb[n],healthy[n]) for n in fb};diags.update(fallback=fd,healthy=hd);rule=fallback
    preds.update(pp);preds['Public persistence']=rt.bounded(pers,final);preds['Public forecast']=final['mu']
    auth=read(ROOT/'outputs/residual_author_public_selection_20261013/chosen.json')['policies'][sc][str(ep)]
    for name in ['TIME-DMF','TTDI']:
        cf=rule[name] if flag.any() else auth[name]
        vv,dg=ex.predict_author(name,final['counts'],final['mu'],final['rad'],final['centers'],ep,list(final['views']),final['errors'],cf,seed=fs,times=query_times(dd,int(ctx['start'])))
        vv=rt.bounded(vv,final)
        if flag.any() and not flag.all():
            vh,_=ex.predict_author(name,final['counts'],final['mu'],final['rad'],final['centers'],ep,list(final['views']),final['errors'],auth[name],seed=fs,times=query_times(dd,int(ctx['start'])))
            vv=np.where(flag,vv,rt.bounded(vh,final))
        preds[name]=vv
    k=rule['PCKV'] if flag.any() else 7
    pc=ex.encode_pckv_all(rec,final['mu'],dd,final['rad'][:,:,0],w,cs,centered=True);pv=ex.decode_pckv_author(pc,final['mu'],final['rad'][:,:,0],ep)
    if k==4:
        pc4=rt.s.d.encode(rec,final['mu'],final['rad'][:,:,0],ep,cs,bins=4);pv=np.where(flag,ex.pckv4(pc4,final['mu'],final['rad'][:,:,0],ep),pv)
    preds['PCKV-GRR+prior']=rt.bounded(pv,final)
    arrays(dst.with_suffix('.npz'),truth=tr,**preds);arrays(OUT/f'forecast_stress/packets/{r.label(ca)}.npz',**final)
    save(dst,dict(case=ca,scene=sc,eps=ep,block=b,condition=co,metrics={n:metrics(a,tr,dd['std']) for n,a in preds.items()},diagnostics=diags,
        sites=len(flag),triggered_sites=int(flag.sum()),old_saturation=float(off['saturated_events'].sum()/max(1,off['active_events'].sum())),
        new_saturation=float(new_off['saturated_events'].sum()/max(1,new_off['active_events'].sum())),seconds=time.perf_counter()-beg,
        evaluation_only_forecast_rmse=metrics(raw['mu'],tr)['rmse'],synthetic_reference=co=='valid-upper-peak'))

def worker(phase,chunk,chunks):
    ct=read(OUT/'forecast_stress/contract.json');jobs=ct['public_cases' if phase=='public' else 'jobs'];errors=[];beg=time.perf_counter()
    for i,ca in enumerate(jobs[chunk::chunks]):
        try:public_job(ca) if phase=='public' else target_job(ca)
        except Exception as exc:errors.append(dict(case=ca,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
        print('FORECAST',phase,chunk,i+1,'/',len(jobs[chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(OUT/f'workers/forecast_{phase}_{chunk}.json',dict(complete=not errors,errors=errors,seconds=time.perf_counter()-beg));assert not errors

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=8);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select()
    else:worker(a.mode,a.chunk,a.chunks)
