"""Retained controls and new epsilon-1 controls; no overwriting older results."""
from pathlib import Path
import importlib.util,sys,time,argparse
sp=importlib.util.spec_from_file_location('budget14',Path(__file__).with_name('run_exploration.py'))
q=importlib.util.module_from_spec(sp);sys.modules[sp.name]=q;sp.loader.exec_module(q)
np,t,d,u,e=q.np,q.t,q.d,q.u,q.e
OUT=q.OUT

def register():
    q.check()
    c=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        d6_candidates=d.candidates('beijing'),trend_candidates=t.CANDIDATES,
        selection='All 8 preceding public blocks x 2 repetitions; mean NRMSE, lexical id tie break. Epsilon-4 policies/predictions copied unchanged.',
        d6='Same underlying events as D10, alternate 6-state release at the same event budget; not the same released packets.',
        trend='Same D10 reports; bounded residual second-difference L1 trend filter as in the retained control, without a public quadratic prior.',
        original='our, GLS, Scalar-D10 and Scalar-D4 matched predictions reused exactly; original model used for additional epsilon-1 cases.',
        extra='Ten previously inspected supplementary blocks per scene; not blind holdout.',
        source_hash=t.sha(__file__))
    q.save(OUT/'controls_contract.json',c)
    print('CONTROLS REGISTERED',flush=True)

def counts6(phase,case,packet,data=None):
    sc,se,b,eps=case
    dst=OUT/f'{phase}_counts6'/f'{q.label(case)}.npz'
    if dst.exists():return np.load(dst)['counts6']
    if 'counts6' in packet:return packet['counts6']
    if data is None:data=d.p.scene_data(sc)
    wi=0 if eps==4 else 3;world=d.p.WORLDS[wi]
    assert world['eps']==eps
    rec=d.p.draw_records(packet['truth'],packet['mu'],data,world,se+b*23+wi*101)
    coins=se+b*41+wi*301
    reproduced,_=d.p.GENERALIZED_ENCODE(rec,packet['mu'],data,packet['rad'][:,:,0],world,coins,'comp','residual')
    assert np.array_equal(reproduced['counts'],packet['counts'])
    cc=d.encode(rec,packet['mu'],packet['rad'][:,:,0],eps,coins,bins=2)
    dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst,counts6=cc)
    return cc

def public(chunk,chunks):
    assert q.read(OUT/'controls_contract.json')['source_hash']==t.sha(__file__)
    ds={}
    for i,case in list(enumerate([c for c in q.cases('public') if c[3]==1]))[chunk::chunks]:
        dst=OUT/'controls_public'/f'{q.label(case)}.json'
        if dst.exists():continue
        sc,se,b,eps=case;packet=d.c.s.load_npz(q.source('public',case))
        if sc not in ds:ds[sc]=d.p.scene_data(sc)
        cc=counts6('public',case,packet,ds[sc]);rows=[]
        for c in d.candidates(sc):
            pred,diag=d.scalar(packet,cc,eps,c)
            pred=np.clip(pred,packet['lo'][:,None,None],packet['hi'][:,None,None])
            rows.append(dict(method='Scalar-D6',choice=c,metrics=t.metric(pred,packet['truth']),diagnostic=diag))
        z=t.design(packet,eps)
        for c in t.CANDIDATES:
            pred,_,diag=t.fit(z,c)
            rows.append(dict(method=t.METHOD,choice=c,metrics=t.metric(pred,packet['truth']),diagnostic=diag))
        q.save(dst,dict(case=case,results=rows));print('CONTROL PUBLIC',i,q.label(case),flush=True)

def select():
    import pandas as pd
    rows=[];pol={}
    for case in [c for c in q.cases('public') if c[3]==1]:
        for r in q.read(OUT/'controls_public'/f'{q.label(case)}.json')['results']:
            rows.append(dict(scene=case[0],eps=case[3],seed=case[1],block=case[2],method=r['method'],candidate=r['choice']['id'],**r['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'controls_public_metrics.csv',index=False)
    score=df.groupby(['scene','eps','method','candidate']).agg(rmse=('rmse','mean'),n=('rmse','size')).reset_index();assert(score.n==16).all()
    score.to_csv(OUT/'controls_public_scores.csv',index=False)
    for (sc,eps,method),sub in score.groupby(['scene','eps','method']):
        cid=sub.sort_values(['rmse','candidate']).iloc[0].candidate
        cfg=next(c for c in (d.candidates(sc) if method=='Scalar-D6' else t.CANDIDATES) if c['id']==cid)
        pol.setdefault(sc,{}).setdefault(str(eps),{})[method]=cfg
    for sc in q.SCENES:
        pol[sc]['4.0']={'Scalar-D6':q.read(d.OUT/'chosen.json')['policies'][sc]['4.0'],t.METHOD:q.read(t.OUT/'chosen.json')['policies'][sc]['4.0']}
    q.save(OUT/'controls_chosen.json',dict(policies=pol,public_only=True,locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(pol,flush=True)

def prepare_extra():
    from data_and_prior import episode
    q.check();assert (OUT/'chosen.json').exists()
    contract=q.read(OUT/'contract.json');ds={};assets={}
    for case in q.cases('extra'):
        sc,se,b,eps=case;dst=q.source('extra',case)
        if dst.exists():continue
        if eps==4:
            dst.parent.mkdir(parents=True,exist_ok=True)
            q.shutil.copy2(u.OUT/'extra_packets'/f'{q.label(case)}.npz',dst)
            continue
        if sc not in ds:ds[sc]=d.p.scene_data(sc)
        data=ds[sc]
        if (sc,se) not in assets:assets[sc,se]=d.c.public_assets(sc,se,data)
        net,R,pvar,errors=assets[sc,se];start=contract['extra_starts'][sc][b]
        truth,mu=episode(data,net,start)
        world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
        event_seed=900000+se+23*b;coins=910000+se+41*b+int(eps)*301
        rec=d.p.draw_records(truth,mu,data,world,event_seed)
        packet,_=d.p.GENERALIZED_ENCODE(rec,mu,data,R,world,coins,'comp','residual')
        packet.update(mu=mu,truth=truth,R=R,pvar=pvar,errors=errors,start=np.array(start),lo=data['lo'],hi=data['hi'],
                      counts4=d.c.encode4(rec,mu,R,eps,coins),counts6=d.encode(rec,mu,R,eps,coins,bins=2),
                      event_seed=np.array(event_seed),codec_seed=np.array(coins))
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst,**packet)
    q.save(OUT/'extra_packet_completion.json',dict(complete=True,cases=120))
    print('EXTRA PACKETS READY',flush=True)

def run(phase,chunk,chunks):
    q.check();pol=q.read(OUT/'controls_chosen.json')['policies'];ds={}
    for i,case in list(enumerate(q.cases(phase)))[chunk::chunks]:
        sc,se,b,eps=case;dst=OUT/f'controls_{phase}'/f'{q.label(case)}.json'
        if dst.exists():continue
        packet=d.c.s.load_npz(q.source(phase,case));preds={};diags={};timer={}
        if phase=='matched':
            preds['our']=packet['our'];wi=0 if eps==4 else 3
            for name in ['GLS','Scalar-D10','Scalar-D4']:
                path=q.ORIGINAL/'test_results'/f'{sc}_{se}_{b}_{wi}_{name}.npz'
                preds[name]=np.load(path)['prediction']
            if eps==4:
                for name,path in [('Scalar-D6',d.OUT),(t.METHOD,t.OUT)]:
                    preds[name]=np.load(path/'test_results'/f'{q.label(case)}.npz')['prediction']
        elif eps==4:
            old=np.load(u.OUT/'extra_results'/f'{q.label(case)}.npz')
            for name in ['our','GLS','Scalar-D10','Scalar-D4','Scalar-D6',t.METHOD]:preds[name]=old[name]
        else:
            args=[packet[k] for k in ['counts','mu','rad','centers','ng','pvar']]
            began=time.perf_counter()
            pred,diag=d.p.fitted_model(sc,*args,eps,list(packet['views']),packet['errors'],d.p.MODEL,alpha=0.,seed=se,steps=160)
            preds['our']=pred;timer['our']=time.perf_counter()-began
            oldpol=q.read(q.ORIGINAL/'chosen.json')['policies'][sc][str(eps)]
            began=time.perf_counter();preds['GLS']=d.c.gls(sc,packet,eps,oldpol['GLS'])[0];timer['GLS']=time.perf_counter()-began
            for name in ['Scalar-D10','Scalar-D4']:preds[name]=d.c.scalar(packet,eps,oldpol[name],name)[0]
        if eps==1:
            if sc not in ds and phase=='matched':ds[sc]=d.p.scene_data(sc)
            cc=packet['counts6'] if phase=='extra' else counts6(phase,case,packet,ds[sc])
            for name in ['Scalar-D6',t.METHOD]:
                c=pol[sc][str(eps)][name];began=time.perf_counter()
                if name=='Scalar-D6':pred,diag=d.scalar(packet,cc,eps,c)
                else:pred,_,diag=t.fit(t.design(packet,eps),c)
                preds[name]=pred;diags[name]=diag;timer[name]=time.perf_counter()-began
        # Reuse previous upgrade at epsilon 4 as a mechanism comparison, not a new run.
        if eps==4:
            old=np.load(e.OUT/f'{phase}_results'/f'{q.label(case)}.npz')
            for oldname in ['exact_upgrade_NLL','exact_upgrade_GLS']:
                preds['previous_'+oldname.removeprefix('exact_upgrade_')]=old[oldname]
        rows=[]
        for name,pred in preds.items():
            pred=np.clip(pred,packet['lo'][:,None,None],packet['hi'][:,None,None]);preds[name]=pred
            rows.append(dict(method=name,metrics=t.metric(pred,packet['truth']),diagnostic=diags.get(name),seconds=timer.get(name)))
        q.save(dst,dict(case=case,phase=phase,results=rows,policy_sha256=t.sha(OUT/'controls_chosen.json')))
        np.savez_compressed(dst.with_suffix('.npz'),truth=packet['truth'],**preds)
        print('CONTROLS',phase,i,q.label(case),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','public','select','prepare-extra','matched','extra'])
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='public':public(a.chunk,a.chunks)
    elif a.mode=='select':select()
    elif a.mode=='prepare-extra':prepare_extra()
    else:run(a.mode,a.chunk,a.chunks)
