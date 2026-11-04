from followup_common import *
import argparse
dp=sys.modules['data_and_prior']
GROUPS={'middle4':[4,5,6,7],'last4':[8,9,10,11]}
PRIORS=[101,211,307]
def data(group):
    path=p.PRIMARY/'work/proposal/data/beijing_canonical.npz';z=packet(path)
    vals=z['values'][:,GROUPS[group]].astype(float);ts=z['time_unix_s'];cal=z['calendar'];cad=max(1.,float(np.median(np.diff(ts))))
    n=len(vals)//8;y=vals[:8*n].reshape(n,8,4).transpose(0,2,1);tw=ts[:8*n].reshape(n,8)
    good=np.all(np.isfinite(y),axis=(1,2))&np.all((np.diff(tw,axis=1)>0)&(np.diff(tw,axis=1)<=2*cad),axis=1)
    y=y[good];cc=cal[:8*n].reshape(n,8,4).mean(1)[good];tt=tw[good,0];duration=((tw[:,-1]-tw[:,0])/cad)[good]
    te=int(.5*len(y));ve=int(.6*len(y));mean=y[:te].mean((0,2));std=np.maximum(y[:te].std((0,2)),1e-3)
    dt=np.log1p(np.maximum(np.r_[1,np.diff(tt)/max(1.,float(np.median(np.diff(tt))))],0))
    return dict(name='beijing',y=(y-mean[None,:,None])/std[None,:,None],cal=cc,ts=tt,dt=dt,mean=mean,std=std,
        cadence=cad,duration=duration,lo=(0-mean)/std,hi=(1000-mean)/std,te=te,ve=ve,hash=r.sha(path))
def register():
    assert not(OUT/'transfer/contract.json').exists();starts={};meta={}
    source=p.scene_data('beijing');source_end=int(source['ts'][source['ve']-1]+8*3600)
    for group in GROUPS:
        dd=data(group);ss=[]
        for s in range(int(.8*len(dd['ts']))+8,len(dd['ts'])-8):
            if dd['ts'][s]<=source_end:continue
            if np.max(np.diff(dd['ts'][s-8:s+8]))<=4*dd['cadence']*8 and (not ss or s>=ss[-1]+8):ss.append(s)
        assert len(ss)>=20
        starts[group]=np.asarray(ss)[np.linspace(0,len(ss)-1,20,dtype=int)].tolist()
        meta[group]=dict(public_end=int(dd['ts'][dd['ve']-1]),test_start=int(dd['ts'][starts[group][0]]),test_end=int(dd['ts'][starts[group][-1]+7]))
    jobs=[[g,pr,rep,b,eps] for b in range(20) for pr in PRIORS for rep in [0,1] for eps in [1.,4.] for g in GROUPS]
    save(OUT/'transfer/contract.json',dict(created_utc=stamp(),groups=GROUPS,starts=starts,metadata=meta,cases=jobs,
        source_end=source_end,public_normalization='first50% of each target group',context='target public50-60% fixed rollout error radius/variance; no model fitting',
        weights_and_partner='Frozen source air policies without target calibration or selection; same frozen C4 checkpoints',
        exposure='Additional source-disjoint station groups, NOT claimed unexposed. Last4 used in earlier transfer; old air_unseen_stations artifact leaves middle4 exposure uncertain. Dense periods are not independent new datasets.',
        purpose='Test direct source-policy transfer and large-error sensitivity on all eight other stations, without new method selection.',
        comparisons=['original','our','auxiliary'],source_sha=r.sha(__file__),policy_sha=r.sha(HOUR/'contract.json')))
    print('TRANSFER REGISTERED',len(jobs),'cases',flush=True)
def prepare():
    cfg=read(OUT/'transfer/contract.json')
    for group in GROUPS:
        dd=data(group)
        for prior in PRIORS:
            out=OUT/f'transfer/context/{group}_{prior}';out.mkdir(parents=True,exist_ok=True)
            if (out/'complete.json').exists():continue
            net,_,_,_=d.c.public_assets('beijing',prior,p.scene_data('beijing'))
            errors=[]
            for start in range(dd['te']+8,dd['ve']-8,8):
                tr,mu=dp.episode(dd,net,start);errors.append(tr-mu)
            errors=np.array(errors);R=np.maximum(.15,np.quantile(abs(errors),.90,axis=(0,3)));pv=np.maximum(.03,np.mean(errors**2,axis=(0,3)))
            for b,start in enumerate(cfg['starts'][group]):
                tr,mu=dp.episode(dd,net,start)
                np.savez_compressed(out/f'{b}.npz',truth=tr,mu=mu,R=R,pvar=pv,errors=errors,lo=dd['lo'],hi=dd['hi'],std=dd['std'],start=start)
            save(out/'complete.json',dict(complete=True,public_error_episodes=len(errors),target_episodes=20))
            print('TRANSFER CONTEXT',group,prior,len(errors),flush=True)
def run(chunk,chunks):
    cfg=read(OUT/'transfer/contract.json');fc=frozen();ddc={}
    for j,case in enumerate(cfg['cases'][chunk::chunks]):
        group,prior,rep,b,eps=case;key='_'.join(map(str,case));dst=OUT/f'transfer/results/{key}.json'
        if dst.exists():continue
        if group not in ddc:ddc[group]=data(group)
        dd=ddc[group];ctx=packet(OUT/f'transfer/context/{group}_{prior}/{b}.npz')
        es,cs,fs=[int(v) for v in np.random.SeedSequence([2026101510,list(GROUPS).index(group),prior,rep,b,int(eps)]).generate_state(3)]
        world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
        records=p.draw_records(ctx['truth'],ctx['mu'],dd,world,es)
        pk,_=p.GENERALIZED_ENCODE(records,ctx['mu'],dd,ctx['R'],world,cs,'comp','residual')
        pk.update({k:ctx[k] for k in ['mu','pvar','errors','lo','hi']})
        st=time.perf_counter();old,diag=p.fitted_model('beijing',*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],eps,list(pk['views']),pk['errors'],p.MODEL,alpha=0,seed=fs,steps=160)
        old=np.clip(old,dd['lo'][:,None,None],dd['hi'][:,None,None]);oldsec=time.perf_counter()-st
        policy=fc['policies']['beijing'][str(eps)];st=time.perf_counter();aux,adiag=r.fit_aux({k:pk[k] for k in u.ALLOWLIST},eps,policy);auxsec=time.perf_counter()-st
        preds=dict(original=old,auxiliary=aux,our=old+policy['weight']*(aux-old))
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=ctx['truth'],**preds)
        pdst=OUT/f'transfer/packets/{key}.npz';pdst.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(pdst,**{k:pk[k] for k in u.ALLOWLIST+['pvar']},truth=ctx['truth'],R=ctx['R'],event_seed=es,codec_seed=cs,start=ctx['start'])
        save(dst,dict(case=case,metrics={k:metrics(v,ctx['truth']) for k,v in preds.items()},original_diagnostic=diag,auxiliary_diagnostic=adiag,seconds=dict(original=oldsec,auxiliary=auxsec)))
        if j%10==0:print('TRANSFER',chunk,j,key,flush=True)
    save(OUT/f'transfer/worker_{chunk}.json',dict(complete=True,cases=len(cfg['cases'][chunk::chunks])))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='prepare':prepare()
    else:run(a.chunk,a.chunks)
