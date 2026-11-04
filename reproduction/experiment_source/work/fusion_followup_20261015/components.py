from followup_common import *
import argparse, contextlib, types
VARIANTS=['same_partition','uniform_clock','persistence']
BLOCKS=[0,4,8,12,16,20,24,28,32,37]
DATA={};PERSIST={}
def data(sc):
    if sc not in DATA:DATA[sc]=p.scene_data(sc)
    return DATA[sc]
def persistence(sc,start):
    dd=data(sc);mu=np.repeat(dd['y'][int(start)-1][:,None,:],8,axis=1)
    if sc not in PERSIST:
        errors=[]
        for s in range(dd['te']+8,(dd['te']+dd['ve'])//2-8,8):
            tr=dd['y'][s:s+8].transpose(1,0,2);pred=np.repeat(dd['y'][s-1][:,None,:],8,axis=1);errors.append(tr-pred)
        err=np.array(errors);roll=[]
        for s in np.unique(np.linspace(dd['te']+1,dd['ve']-9,25,dtype=int)):
            roll.append(dd['y'][s:s+8].transpose(1,0,2)-np.repeat(dd['y'][s-1][:,None,:],8,axis=1))
        roll=np.array(roll);PERSIST[sc]=dict(errors=err,R=np.maximum(.15,np.quantile(abs(roll),.90,axis=(0,3))),pvar=np.maximum(.03,np.mean(roll**2,axis=(0,3))))
    return dict(mu=mu,**PERSIST[sc])
@contextlib.contextmanager
def alteration(variant):
    changed=[];mask=e.MASK
    if variant=='same_partition':e.MASK=np.stack([mask[0],mask[0]])
    elif variant=='uniform_clock':
        original=t.m.clock_estimate
        def uniform(counts,eps,views):
            wt=original(counts,eps,views);active=wt[...,1:].sum(-1,keepdims=True);wt[...,1:]=active/4;return wt
        for mod in [t.m,sys.modules['model_upgrade']]:
            changed.append((mod,mod.clock_estimate));mod.clock_estimate=uniform
    try:yield
    finally:
        e.MASK=mask
        for mod,fn in changed:mod.clock_estimate=fn
def encode(records,ctx,dd,world,coins,variant):
    fun=p.GENERALIZED_ENCODE
    if variant=='same_partition':
        env=dict(fun.__globals__);env['CUTS']=[p.CUTS[0],p.CUTS[0]]
        fun=types.FunctionType(fun.__code__,env,'duplicate_partitions',fun.__defaults__,fun.__closure__)
    pk,offline=fun(records,ctx['mu'],dd,ctx['R'],world,coins,'comp','residual')
    if variant=='same_partition':pk['views']=np.array([0,0])
    pk.update({k:ctx[k] for k in ['mu','errors','pvar']});pk.update(lo=dd['lo'],hi=dd['hi'])
    return pk,offline
def fit(sc,pk,eps,seed,variant,policy):
    with alteration(variant):
        old,diag=p.fitted_model(sc,*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],eps,list(pk['views']),pk['errors'],p.MODEL,alpha=0.,seed=seed,steps=160)
        old=np.clip(old,pk['lo'][:,None,None],pk['hi'][:,None,None])
        aux,adiag=r.fit_aux({k:pk[k] for k in u.ALLOWLIST},eps,policy)
    return old,aux,dict(original=diag,auxiliary=adiag)
def register():
    assert not (OUT/'components/contract.json').exists()
    pub=[[sc,se,b,ep,v] for sc in r.SCENES for se in [211,307] for b in range(8) for ep in [1.,4.] for v in VARIANTS]
    tests=[[sc,pr,b,wi,v] for b in BLOCKS for sc in r.SCENES for pr in [101,211] for wi in [0,3] for v in VARIANTS]
    save(OUT/'components/contract.json',dict(created_utc=stamp(),public_cases=pub,test_cases=tests,variants=VARIANTS,
        same_partition='Two equal cohorts both use four uniform cells; same N,D10,epsilon,events and random uniforms. Exact auxiliary integration mask adjusted to actual views[0,0].',
        uniform_clock='Keep report-inferred total participation, replace Bernstein shape by equal active coefficients. Applied to BOTH original and auxiliary branches.',
        persistence='Replace deep forecast by latest public eight-node field repeated over forecast horizon; recalculate public radius/error moments on same public periods. No current private observation enters it.',
        calibration='Keep each scene/budget source-selected auxiliary/configuration. Refit only fusion weight for each intervention on eight preceding public blocks x two repetitions; target never selects weight.',
        inference='Fixed component interventions test dependence of current method; not globally retuned competing architectures.',
        test_scope='10 fixed evenly spread blocks, two frozen predictor contexts, epsilon1/4, fresh-hour rep0 packets;360 interventions,120 full comparisons.',
        no_private_extra_release='Each acquisition change is an exclusive simulated protocol, not combined extra information.',source_sha=r.sha(__file__)))
    print('COMPONENT REGISTERED',len(pub),len(tests),flush=True)
def public(chunk,chunks):
    cfg=read(OUT/'components/contract.json');fc=frozen()
    for j,case in enumerate(cfg['public_cases'][chunk::chunks]):
        sc,se,b,eps,variant=case;key='_'.join(map(str,case));dst=OUT/f'components/public/{key}.json'
        if dst.exists():continue
        ctx=packet(r.x.src('public',[sc,se,b,eps]));dd=data(sc);ctx['R']=ctx['rad'][:,:,0]
        wi=0 if eps==4 else 3;world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
        rec=p.draw_records(ctx['truth'],ctx['mu'],dd,world,se+b*23+wi*101)
        if variant=='persistence':ctx.update(persistence(sc,int(ctx['start'])))
        pk,_=encode(rec,ctx,dd,world,se+b*41+wi*301,variant)
        old,aux,diags=fit(sc,pk,eps,se,variant,fc['policies'][sc][str(eps)])
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=ctx['truth'],original=old,auxiliary=aux)
        save(dst,dict(case=case,diagnostics=diags))
        if j%15==0:print('COMP PUBLIC',chunk,j,len(cfg['public_cases'][chunk::chunks]),flush=True)
    save(OUT/f'components/public_worker_{chunk}.json',dict(complete=True))
def select():
    cfg=read(OUT/'components/contract.json');rows=[]
    for sc in r.SCENES:
        for ep in [1.,4.]:
            for v in VARIANTS:
                zz=[packet(OUT/f'components/public/{"_".join(map(str,c))}.npz') for c in cfg['public_cases'] if c[0]==sc and c[3]==ep and c[4]==v]
                err=np.concatenate([(z['original']-z['truth']).ravel() for z in zz]);delta=np.concatenate([(z['auxiliary']-z['original']).ravel() for z in zz])
                weight=float(np.clip(-np.mean(err*delta)/(np.mean(delta**2)+.05*np.mean(err**2)),0,1))
                rows.append(dict(scene=sc,eps=ep,variant=v,weight=weight,original_public_mse=float(np.mean(err**2)),fused_public_mse=float(np.mean((err+weight*delta)**2))))
    save(OUT/'components/policies.json',dict(created_utc=stamp(),policies=rows,public_only=True));print('COMPONENT POLICIES FROZEN',flush=True)
def test(chunk,chunks):
    cfg=read(OUT/'components/contract.json');pol=read(OUT/'components/policies.json')['policies'];fc=frozen()
    for j,case in enumerate(cfg['test_cases'][chunk::chunks]):
        sc,pr,b,wi,variant=case;key='_'.join(map(str,case));dst=OUT/f'components/results/{key}.json'
        if dst.exists():continue
        base=f'{sc}_{pr}_0_{b}_{wi}';ctx=packet(HOUR/f'packets/{base}.npz');dd=data(sc);world=fc['worlds'][wi];eps=world['eps']
        rec=p.draw_records(ctx['truth'],ctx['mu'],dd,world,int(ctx['event_seed']))
        if variant=='persistence':ctx.update(persistence(sc,int(ctx['start'])))
        pk,off=encode(rec,ctx,dd,world,int(ctx['codec_seed']),variant)
        weight=next(x['weight'] for x in pol if x['scene']==sc and x['eps']==eps and x['variant']==variant)
        old,aux,diag=fit(sc,pk,eps,int(ctx['fit_seed']),variant,fc['policies'][sc][str(float(eps))]);new=old+weight*(aux-old)
        full=packet(HOUR/f'results/{base}.npz');preds=dict(original=old,our=new,auxiliary=aux,full_our=full['our'],full_original=full['original'])
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=ctx['truth'],**preds)
        save(dst,dict(case=case,eps=eps,weight=weight,metrics={k:metrics(z,ctx['truth']) for k,z in preds.items()},diagnostics=diag,
            saturation_fraction=float(off['saturated_events'].sum()/max(1,off['active_events'].sum())),additional_private_releases=0))
        if j%15==0:print('COMPONENT',chunk,j,len(cfg['test_cases'][chunk::chunks]),flush=True)
    save(OUT/f'components/test_worker_{chunk}.json',dict(complete=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='public':public(a.chunk,a.chunks)
    elif a.mode=='select':select()
    else:test(a.chunk,a.chunks)
