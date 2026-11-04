"""Whole-system interventions using the frozen repaired reconstruction."""
from completion_env import *
import argparse,traceback,types
import external as ex
DATA={};PERSIST={}

def data(sc):
    if sc not in DATA:DATA[sc]=p.scene_data(sc)
    return DATA[sc]

def persist(sc,start):
    # Retain the archived component intervention: last public eight-node field.
    dd=data(sc);mu=np.repeat(dd['y'][int(start)-1][:,None,:],8,axis=1)
    if sc not in PERSIST:
        errors=[]
        for start_ in range(dd['te']+8,(dd['te']+dd['ve'])//2-8,8):
            tr=dd['y'][start_:start_+8].transpose(1,0,2);pr=np.repeat(dd['y'][start_-1][:,None,:],8,axis=1);errors.append(tr-pr)
        roll=[]
        for start_ in np.unique(np.linspace(dd['te']+1,dd['ve']-9,25,dtype=int)):
            roll.append(dd['y'][start_:start_+8].transpose(1,0,2)-np.repeat(dd['y'][start_-1][:,None,:],8,axis=1))
        er=np.asarray(errors);rr=np.asarray(roll)
        PERSIST[sc]=dict(errors=er,R=np.maximum(.15,np.quantile(abs(rr),.9,axis=(0,3))),pvar=np.maximum(.03,np.mean(rr**2,axis=(0,3))))
    return dict(mu=mu,**PERSIST[sc])

def encode(rec,ctx,dd,w,coins,v):
    fn=p.GENERALIZED_ENCODE
    if v=='same_partition':
        env=dict(fn.__globals__);env['CUTS']=[p.CUTS[0],p.CUTS[0]]
        fn=types.FunctionType(fn.__code__,env,'same_partition',fn.__defaults__,fn.__closure__)
    pk,off=fn(rec,ctx['mu'],dd,ctx['R'],w,coins,'comp','residual')
    if v=='same_partition':pk['views']=np.array([0,0])
    pk.update({k:ctx[k] for k in ['mu','errors','pvar']});pk.update(lo=dd['lo'],hi=dd['hi'],std=dd['std'])
    return pk,off

def inputs(ca,phase):
    fc=read(HOUR/'contract.json')
    if phase=='public':
        sc,se,b,ep,v=ca;dd=data(sc);ctx=packet(r.x.src('public',[sc,se,b,ep]));ctx['R']=ctx['rad'][:,:,0]
        wi=0 if ep==4 else 3;w=dict(N=2048,eps=ep,rho=.6,alpha=0.,attack='positive')
        es=se+b*23+wi*101;coins=se+b*41+wi*301;fs=se
    else:
        sc,se,b,wi,v=ca;dd=data(sc);ctx=packet(HOUR/f'packets/{sc}_{se}_0_{b}_{wi}.npz');w=fc['worlds'][wi];ep=float(w['eps'])
        es=int(ctx['event_seed']);coins=int(ctx['codec_seed']);fs=int(ctx['fit_seed'])
    rec=p.draw_records(ctx['truth'],ctx['mu'],dd,w,es)
    if v=='persistence':ctx.update(persist(sc,int(ctx['start'])))
    pk,off=encode(rec,ctx,dd,w,coins,v)
    return sc,ep,pk,ctx['truth'],off,fs,v

def register():
    src=read(FOLLOW/'components/contract.json')
    save(OUT/'components/contract.json',dict(time=stamp(),public_cases=src['public_cases'],test_cases=src['test_cases'],
        unchanged_interventions=src['variants'],rule='Apply intervention to Base and repaired auxiliary. Retain final selected auxiliary configuration; refit mixture weight on preceding public data. Both source and intervention use the same completed reconstruction implementation.',
        persistence='Archived component: last public eight-node field, distinct from last-value fallback. Reuse exact old calibration and periods for version comparability.',
        target_scope='Development/version replay. No untouched-environment claim.',code_sha=sha(Path(__file__))))

def compute(ca,phase):
    dst=OUT/f'components/{phase}/{r.label(ca)}.json'
    if dst.exists():return
    sc,ep,pk,tr,off,seed,v=inputs(ca,phase);z=complete_input(sc,pk);rule=rules()[sc][str(ep)];beg=time.perf_counter()
    assert not gate(z).any()
    with alteration(z,v=='uniform_clock'):base,bd=rt.s.base_fit(sc,pk,ep,seed)
    preds,diag=solve(sc,pk,ep,rule,base,uniform=v=='uniform_clock')
    if phase=='target':
        weights=read(OUT/'components/policies.json')['weights'];w=next(x['weight'] for x in weights if x['scene']==sc and x['eps']==ep and x['variant']==v)
        preds['our']=rt.mix(base,preds['Auxiliary'],w,z)
    arrays(dst.with_suffix('.npz'),truth=tr,**preds)
    save(dst,dict(case=ca,scene=sc,eps=ep,variant=v,metrics={n:metrics(a,tr,pk['std']) for n,a in preds.items()},diagnostics=diag,base_diagnostic=bd,
        saturation=float(off['saturated_events'].sum()/max(1,off['active_events'].sum())),seconds=time.perf_counter()-beg))

def select():
    ct=read(OUT/'components/contract.json');rows=[]
    for sc in r.SCENES:
        for ep in [1.,4.]:
            for v in ct['unchanged_interventions']:
                cs=[ca for ca in ct['public_cases'] if ca[0]==sc and ca[3]==ep and ca[-1]==v]
                vs=[packet(OUT/f'components/public/{r.label(ca)}.npz') for ca in cs]
                rows.append(dict(scene=sc,eps=ep,variant=v,**rt.choose_weight([z['Base'] for z in vs],[z['Auxiliary'] for z in vs],[z['truth'] for z in vs])))
    save(OUT/'components/policies.json',dict(time=stamp(),weights=rows,public_only=True))

def native_controls(j):
    dst=OUT/f'native_controls/{j["id"]}.json'
    if dst.exists():return
    sc=j['scene'];row=j['metadata'];se=row['seed'];b=row['block'];wi=row['world'];ep=float(row['eps']);tag=f'{sc}_{se}_{b}_{wi}'
    src=ROOT/'outputs/residual_native_acquisition_20261013';pk=packet(ROOT/j['packet']);dd=packet(src/f'dataset_{sc}.npz');dd['name']=str(dd['name']);w=p.WORLDS[wi]
    rec=p.draw_records(pk['truth'],pk['mu'],dd,w,se+b*23+wi*101)
    for k,t in np.ndindex(pk['truth'].shape[:2]):
        ix=np.argmin(abs(rec['u'][k,t,:,None]-pk['native_u'][t]),axis=-1)
        rec['u'][k,t]=pk['native_u'][t,ix];rec['y'][k,t]=pk['dense'][k,t,ix]
    coins=se+b*41+wi*301
    replay,_=p.GENERALIZED_ENCODE(rec,pk['mu'],dd,pk['rad'][:,:,0],w,coins,'comp','residual')
    assert np.array_equal(replay['counts'],pk['counts'])
    preds={};refs={}
    for name in ['TIME-DMF','TTDI']:
        path=src/f'results/{tag}_{name}.npz';preds[name]=packet(path)['prediction'];refs[name]=dict(file=str(path.relative_to(ROOT)),sha=sha(path))
    pc=ex.encode_pckv_all(rec,pk['mu'],dd,pk['rad'][:,:,0],w,coins,centered=True)
    preds['PCKV-GRR+prior']=rt.bounded(ex.decode_pckv_author(pc,pk['mu'],pk['rad'][:,:,0],ep),pk)
    preds['Public persistence']=rt.bounded(persist_field(dd,int(pk['start']),pk['mu'].shape),pk)
    preds['Public forecast']=pk['mu']
    arrays(dst.with_suffix('.npz'),truth=pk['truth'],**preds)
    save(dst,dict(job=j,metrics={n:metrics(a,pk['truth'],pk['std']) for n,a in preds.items()},exact_old_counts=True,author_sources=refs,
        pckv='Original corrected key/value aggregation; exclusive seven-cell report at same epsilon. Fixed original main-table public-prior interface, no target-based K choice.'))

def worker(phase,chunk,chunks):
    ct=read(OUT/'components/contract.json');errs=[];beg=time.perf_counter()
    jobs=ct['public_cases' if phase=='public' else 'test_cases']
    if phase=='native':jobs=[j for j in read(OUT/'replay_contract.json')['jobs'] if j['suite']=='native']
    for i,ca in enumerate(jobs[chunk::chunks]):
        try:native_controls(ca) if phase=='native' else compute(ca,phase)
        except Exception as exc:errs.append(dict(case=ca,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errs[-1],flush=True)
        if (i+1)%10==0:print('COMPONENT',phase,chunk,i+1,'/',len(jobs[chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(OUT/f'workers/components_{phase}_{chunk}.json',dict(complete=not errs,errors=errs,seconds=time.perf_counter()-beg));assert not errs

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=8);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select()
    else:worker(a.mode,a.chunk,a.chunks)
