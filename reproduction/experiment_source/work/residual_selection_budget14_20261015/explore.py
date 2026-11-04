"""Frozen-channel exploration: public trust envelopes and public aggregation.

All writes are isolated. The retained manuscript, measurements and controls are
read-only. Public calibration, inference, and target scoring have separate APIs.
"""
from pathlib import Path
import argparse, importlib.util, sys, os, time, json
sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
sp = importlib.util.spec_from_file_location('budget14_frozen',ROOT/'work/residual_decoder_budget14_20261014/run_exploration.py')
q = importlib.util.module_from_spec(sp); sys.modules[sp.name] = q; sp.loader.exec_module(q)
np,t,d,u,e,m = q.np,q.t,q.d,q.u,q.e,q.m
from scipy.optimize import minimize, linprog
OUT = ROOT/'outputs/residual_selection_budget14_20261015'
BASES = ['previous_GLS','candidate']
CAPS = [None,1.,2.,4.]
TRUST = [dict(id=f'{b}_cap{v if v is not None else "inf"}',base=b,cap=v) for b in BASES for v in CAPS]
POOL = ['our','GLS','Scalar-D10',t.METHOD,'previous_GLS','previous_NLL','candidate','candidate_NLL','trust_selected']

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):
    p=Path(p); assert p.resolve().is_relative_to(OUT.resolve())
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=d.p.json_default),encoding='utf-8')
def packet(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def cases(phase):
    if phase!='remaining':return q.cases(phase)
    return [[sc,se,b,eps] for sc in q.SCENES for eps in q.EPS for se in [101,211] for b in range(8)]
def src(phase,case):
    if phase=='remaining':return OUT/'remaining_packets'/f'{q.label(case)}.npz'
    return q.source(phase,case)
def clamp(pred,p): return np.clip(pred,p['lo'][:,None,None],p['hi'][:,None,None])

def register():
    q.check();remaining={}
    for sc in q.SCENES:
        data=d.p.scene_data(sc);used=set()
        starts=d.p.SPLIT[sc]['starts']+read(q.OUT/'contract.json')['extra_starts'][sc]
        for st in starts:used.update(range(st,st+8))
        free=[]
        for st in range(data['ve']+8,len(data['y'])-7):
            block=set(range(st,st+8))
            if not (block&used):free.append(st);used|=block
        assert len(free)>=8
        remaining[sc]=[free[i] for i in np.linspace(0,len(free)-1,8,dtype=int)]
    old=[q.OUT/'final_analysis/all_summary.csv',q.OUT/'chosen.json',q.OUT/'controls_chosen.json',u.OUT/'chosen.json']
    paper=ROOT/'outputs/manuscript_signed_v2_20261014'
    old += [p for p in paper.rglob('*') if p.is_file() and p.suffix in ['.tex','.pdf','.bib']]
    contract=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        purpose='Explore decoder reliability at epsilon 1 and 4 and recommend a main-paper method; exclude D4 from new comparisons, preserve historical evidence.',
        unchanged='Frozen public deep predictor, residual acquisition, complementary cohorts, D10 encoder, 75-update per-view clock, full-event event-level epsilon-LDP.',
        conditions=dict(N=2048,rho=.6,alpha=0.,eps=[1.,4.],windows=8,nodes=8,public_blocks=8,matched_blocks=20,extra_blocks=10,remaining_blocks=8,repetitions=2),
        previous_completion='Complete epsilon-1 policies using precisely the previous 130 boxed public candidates. Epsilon-4 choices and results are inherited. Exact clipped reconstruction then uses those frozen parameters.',
        trust_candidates=TRUST,
        trust_formula='b=mean public errors, s=sqrt(max(mean((error-b)^2),0.03)); x lower=max(physical lower,min(-1,(b-k*s)/R)), upper=min(physical upper,max(1,(b+k*s)/R)). k=infinity is the identical-solver removal control. Physical bounds remain mandatory.',
        trust_selection='Minimum mean public episode NRMSE per scene/budget. Also retain each fixed k and each base. No target-dependent switching.',
        trust_assumption='Public error dispersion identifies plausible extrapolation; this is not a coverage guarantee, and bounds may exclude targets under distribution shift.',
        aggregation_pool=POOL,
        aggregation='Fixed nonnegative weights summing to one, learned only on preceding public predictions. Mean stack minimizes average node MSE plus 0.05*public our MSE*||w-e_our||^2. Robust stack minimizes half mean + half maximum public-block MSE plus the same ridge. Also evaluate equal-weight and public single-winner controls. No target tuning, no CV generalization claim.',
        aggregation_design='Base policies have used the same public calibration blocks. These weights are a second calibration stage, not independent validation of base selection. Constants and pool frozen before new targets.',
        inference_allowlist=u.ALLOWLIST+['pvar'],
        remaining_starts=remaining,
        remaining_status='Selected from metadata only before this round evaluates them; disjoint from the 20 matched and 10 supplementary target episodes. Same datasets and development series, not claimed never inspected elsewhere in the project, not an external blind replication.',
        recommendation='Evaluate scene/budget cells, block wins after averaging repetitions, worst-cell deterioration, transfer and complexity. Do not choose per-test-cell winners as a policy. Distinguish best accuracy candidate from a supported manuscript replacement.',
        source_hashes={str(Path(p).relative_to(ROOT)):t.sha(p) for p in [__file__,q.__file__,u.__file__,e.__file__]},
        retained_hashes={str(p.relative_to(ROOT)):t.sha(p) for p in old})
    dst=OUT/'contract.json'
    if dst.exists():contract['created_utc']=read(dst)['created_utc'];assert contract==read(dst)
    else:save(dst,contract)
    print('REGISTERED',remaining,flush=True)

def check():
    c=read(OUT/'contract.json')
    assert all(t.sha(ROOT/p)==h for p,h in c['source_hashes'].items())

def old_public(chunk,chunks):
    check()
    for i,case in list(enumerate([c for c in cases('public') if c[3]==1.]))[chunk::chunks]:
        dst=OUT/'old_public'/f'{q.label(case)}.json'
        if dst.exists():continue
        p=packet(src('public',case));z=u.design(p,case[3]);rows=[];preds=[];last=None;warm=None
        for c in u.CANDIDATES:
            group=(c['loss'],c['eta'],c['frame'])
            if group!=last:warm=None
            pred,warm,diag=u.fit(z,c,warm);last=group
            rows.append(dict(choice=c,metrics=t.metric(pred,p['truth']),diagnostic=diag));preds.append(pred)
        save(dst,dict(case=case,results=rows));np.savez_compressed(dst.with_suffix('.npz'),predictions=np.array(preds))
        print('OLD-PUBLIC',i,q.label(case),len(rows),flush=True)

def select_old():
    import pandas as pd
    check();rows=[];pol={}
    for case in [c for c in cases('public') if c[3]==1.]:
        for r in read(OUT/'old_public'/f'{q.label(case)}.json')['results']:
            rows.append(dict(scene=case[0],eps=case[3],seed=case[1],block=case[2],candidate=r['choice']['id'],**r['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'old_public_metrics.csv',index=False)
    score=df.groupby(['scene','eps','candidate']).rmse.mean().reset_index()
    for sc in q.SCENES:
        pol[sc]={}
        for eps in q.EPS:
            pol[sc][str(eps)]={}
            for loss in ['GLS','NLL']:
                if eps==4.:c=read(u.OUT/'chosen.json')['policies'][sc]['4.0']['upgrade_'+loss]
                else:
                    g=score[(score.scene==sc)&score.candidate.str.startswith(loss.lower()+'_')]
                    cid=g.sort_values(['rmse','candidate']).iloc[0].candidate;c=u.BY_ID[cid]
                pol[sc][str(eps)]['previous_'+loss]=c
    save(OUT/'previous_chosen.json',dict(policies=pol,selection='original boxed public grid; no target use',locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(pol,indent=2,default=d.p.json_default),flush=True)

def affine_fit(w):
    H=np.c_[1-m.GRID,m.GRID];lo=w['lower'];hi=w['upper']
    A=np.r_[H,-H];b=np.r_[-lo,hi]
    def fun(v):
        val,g=e.smooth(w,H@v);return u.N*val,u.N*H.T@g
    cons=[dict(type='ineq',fun=lambda v:A@v+b,jac=lambda v:A)]
    sols=[]
    for v0 in [np.zeros(2),np.array([w['center'][0],w['center'][-1]])]:
        feas=minimize(lambda v:(.5*np.sum((v-v0)**2),v-v0),np.zeros(2),jac=True,method='SLSQP',constraints=cons,options=dict(ftol=1e-12,maxiter=200))
        sol=minimize(fun,feas.x,jac=True,method='SLSQP',constraints=cons,options=dict(ftol=1e-11,maxiter=1000))
        assert np.min(A@sol.x+b)>-1e-7
        sols.append((fun(sol.x)[0],sol.x,sol.success,sol.nit))
    _,v,success,nit=min(sols,key=lambda s:s[0]);x=H@v;_,g=e.smooth(w,x)
    lp=linprog(H.T@g,A_ub=-A,b_ub=b,bounds=[(None,None)]*2,method='highs');assert lp.success
    return x,dict(objective=e.smooth(w,x)[0],stationarity_gap=max(0.,float(g@x-lp.fun)),success=bool(success),iterations=int(nit),outside_range=float(np.mean(abs(x)>1+1e-8)),global_optimum_claimed=False)

def make_trust(z,p,eps,choice,base_cfg,i):
    if choice['base']=='previous_GLS':
        w=e.make_window(z,i,base_cfg,eps)
        w.update(D=t.D2,muR=z['mu'].reshape(-1,8)[i]/z['R'].ravel()[i],historical_center=z['prior_center'][i])
    else:w=q.make_window(z,i,base_cfg,eps)
    if choice['cap'] is not None:
        err=p['errors'];bias=err.mean(0);sd=np.sqrt(np.maximum(np.mean((err-bias[None])**2,axis=0),.03))
        R=z['R'].ravel()[i];bb=bias.reshape(-1,8)[i];ss=sd.reshape(-1,8)[i];k=choice['cap']
        w['lower']=np.maximum(w['lower'],np.minimum(-1.,(bb-k*ss)/R))
        w['upper']=np.minimum(w['upper'],np.maximum(1.,(bb+k*ss)/R))
    assert np.all(w['lower']<=0) and np.all(w['upper']>=0)
    return w

def trust_fit(p,eps,choice,base_cfg):
    # The helper gets only released statistics and frozen public context.
    p={k:p[k] for k in u.ALLOWLIST};z=u.design(p,eps);xs=[];diags=[];began=time.perf_counter()
    for i in range(len(z['a'])):
        w=make_trust(z,p,eps,choice,base_cfg,i)
        x,diag=affine_fit(w) if w['tau'] is None else q.solve(w)
        diag['at_trust_boundary_fraction']=float(np.mean((abs(x-w['lower'])<1e-6)|(abs(x-w['upper'])<1e-6)))
        xs.append(x);diags.append(diag)
    pred=clamp(z['mu']+z['R'][...,None]*np.array(xs).reshape(z['shape']),p)
    return pred,dict(seconds=time.perf_counter()-began,windows=diags,max_stationarity_gap=max(v['stationarity_gap'] for v in diags))

def previous_fit(z,choice,eps):
    if choice['tau'] is not None:return e.fit(z,choice,eps)
    start=time.perf_counter();xs=[];diags=[]
    for i in range(len(z['a'])):
        w=e.make_window(z,i,choice,eps);x,diag=affine_fit(w);xs.append(x);diags.append(diag)
    return clamp(z['mu']+z['R'][...,None]*np.array(xs).reshape(z['shape']),z),dict(seconds=time.perf_counter()-start,windows=diags)

def base_configs(sc,eps):
    return {'previous_GLS':read(OUT/'previous_chosen.json')['policies'][sc][str(eps)]['previous_GLS'],
            'candidate':read(q.OUT/'chosen.json')['policies'][sc][str(eps)]['candidate']}

def validate():
    check();rows=[]
    for sc in q.SCENES:
        for eps in q.EPS:
            p=packet(src('public',[sc,211,0,eps]));z=u.design(p,eps);cfg=base_configs(sc,eps)
            for choice in [TRUST[1],TRUST[6]]:
                w=make_trust(z,p,eps,choice,cfg[choice['base']],0)
                x=np.clip(z['prior_center'][0],w['lower'],w['upper'])
                assert np.all(w['lower']<=x) and np.all(x<=w['upper'])
                _,g=e.smooth(w,x);h=1e-6
                num=np.array([(e.smooth(w,x+h*np.eye(8)[j])[0]-e.smooth(w,x-h*np.eye(8)[j])[0])/(2*h) for j in range(8)])
                err=float(abs(g-num).max());assert err<1e-7
                xx,diag=affine_fit(w) if w['tau'] is None else q.solve(w)
                poison=dict(p,truth=np.full_like(p['truth'],1e12));zz=u.design(poison,eps)
                ww=make_trust(zz,poison,eps,choice,cfg[choice['base']],0)
                assert all(np.array_equal(w[k],ww[k]) for k in ['P','center','lower','upper','a'])
                rows.append(dict(scene=sc,eps=eps,choice=choice,gradient_error=err,**diag))
    save(OUT/'validation.json',dict(status='PASS',target_excluded=True,checks=rows))
    print('VALIDATED trust envelopes, gradients, target exclusion',flush=True)

def public_new(chunk,chunks):
    check();assert read(OUT/'validation.json')['status']=='PASS'
    policies=read(OUT/'previous_chosen.json')['policies'];orig=read(q.ORIGINAL/'chosen.json')['policies']
    rpol=read(q.OUT/'chosen.json')['policies'];counters=read(q.OUT/'controls_chosen.json')['policies']
    for i,case in list(enumerate(cases('public')))[chunk::chunks]:
        dst=OUT/'public_predictions'/f'{q.label(case)}.json'
        if dst.exists():continue
        sc,se,b,eps=case;p=packet(src('public',case));z=u.design(p,eps);preds={};diags={}
        args=[p[k] for k in ['counts','mu','rad','centers','ng','pvar']]
        preds['our'],diags['our']=d.p.fitted_model(sc,*args,eps,list(p['views']),p['errors'],d.p.MODEL,alpha=0.,seed=se,steps=160)
        preds['GLS'],diags['GLS']=d.c.gls(sc,p,eps,orig[sc][str(eps)]['GLS'])
        preds['Scalar-D10'],diags['Scalar-D10']=d.c.scalar(p,eps,orig[sc][str(eps)]['Scalar-D10'],'Scalar-D10')
        preds[t.METHOD],_,diags[t.METHOD]=t.fit(z,counters[sc][str(eps)][t.METHOD])
        for method in ['previous_GLS','previous_NLL']:
            preds[method],diags[method]=previous_fit(z,policies[sc][str(eps)][method],eps)
        # Reuse exact R1 public predictions. NLL replacement had not been fitted on public data.
        cfg=rpol[sc][str(eps)]['candidate'];index=next(j for j,c in enumerate(q.CANDIDATES) if c['id']==cfg['id'])
        preds['candidate']=packet(q.OUT/'public_results'/f'{q.label(case)}.npz')['predictions'][index]
        preds['candidate_NLL'],diags['candidate_NLL']=q.fit(z,rpol[sc][str(eps)]['candidate_NLL'],eps)
        for choice in TRUST:
            name='trust_'+choice['id']
            if choice['base']=='candidate' and choice['cap'] is None:preds[name]=preds['candidate']
            else:preds[name],diags[name]=trust_fit(p,eps,choice,base_configs(sc,eps)[choice['base']])
        rows=[]
        for name,pred in preds.items():
            preds[name]=clamp(pred,p);rows.append(dict(method=name,metrics=t.metric(preds[name],p['truth']),diagnostic=diags.get(name)))
        save(dst,dict(case=case,results=rows));np.savez_compressed(dst.with_suffix('.npz'),**preds)
        print('NEW-PUBLIC',i,q.label(case),'methods',len(preds),flush=True)

def weights_fit(pred,truth,block,kind):
    # node-mean MSE, then equal public-block weighting (both repetitions together).
    E=(pred-truth[:,None]).reshape(len(pred),len(POOL),-1)
    Cs=np.einsum('bki,bli->bkl',E,E)/E.shape[-1]
    Cs=np.array([Cs[block==j].mean(0) for j in sorted(set(block))]);C=Cs.mean(0)
    a=np.zeros(len(POOL));a[0]=1.;scale=max(float(C[0,0]),1e-12);reg=.05*scale
    if kind=='mean':
        def obj(w):
            diff=w-a;return float(w@C@w+reg*(diff@diff)),2*(C@w+reg*diff)
        sol=minimize(obj,a,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(a),constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(a)))],options=dict(ftol=1e-13,maxiter=1000))
        w=sol.x
    else:
        def obj(y):
            w=y[:-1];diff=w-a;return float(.5*w@C@w+.5*y[-1]+reg*(diff@diff)),np.r_[C@w+2*reg*diff,.5]
        def con(y):return y[-1]-np.einsum('i,bij,j->b',y[:-1],Cs,y[:-1])
        def jac(y):return np.c_[-2*np.einsum('bij,j->bi',Cs,y[:-1]),np.ones(len(Cs))]
        sol=minimize(obj,np.r_[a,np.max(Cs[:,0,0])],jac=True,method='SLSQP',bounds=[(0.,1.)]*len(a)+[(0.,None)],constraints=[dict(type='eq',fun=lambda y:y[:-1].sum()-1,jac=lambda y:np.r_[np.ones(len(a)),0.]),dict(type='ineq',fun=con,jac=jac)],options=dict(ftol=1e-13,maxiter=2000))
        w=sol.x[:-1]
        assert con(sol.x).min()>-1e-7
    assert sol.success,sol.message
    w=np.maximum(w,0);w/=w.sum()
    # Independent Frank-Wolfe simplex stationarity check for the smooth mean stack.
    gap=None
    if kind=='mean':g=obj(w)[1];gap=float(g@w-g.min());assert gap<1e-6
    return w,dict(success=bool(sol.success),objective=float(sol.fun),simplex_gap=gap,public_covariance_min_eigenvalue=float(np.linalg.eigvalsh(C).min()),ridge=reg)

def select_new():
    import pandas as pd
    check();rows=[];pol={}
    for case in cases('public'):
        for r in read(OUT/'public_predictions'/f'{q.label(case)}.json')['results']:
            rows.append(dict(scene=case[0],eps=case[3],seed=case[1],block=case[2],method=r['method'],**r['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'public_metrics.csv',index=False)
    for sc in q.SCENES:
        pol[sc]={}
        for eps in q.EPS:
            sub=df[(df.scene==sc)&(df.eps==eps)];means=sub.groupby('method').rmse.mean()
            choices=sorted(['trust_'+c['id'] for c in TRUST],key=lambda name:(means[name],name))
            trust=choices[0];pred=[];truth=[];blocks=[]
            for case in [c for c in cases('public') if c[0]==sc and c[3]==eps]:
                p=packet(src('public',case));v=packet(OUT/'public_predictions'/f'{q.label(case)}.npz');v['trust_selected']=v[trust]
                pred.append(np.array([v[n] for n in POOL]));truth.append(p['truth']);blocks.append(case[2])
            pred=np.array(pred);truth=np.array(truth);blocks=np.array(blocks)
            wm,dm=weights_fit(pred,truth,blocks,'mean');wr,dr=weights_fit(pred,truth,blocks,'robust')
            errors=np.sqrt(np.mean((pred-truth[:,None])**2,axis=tuple(range(2,pred.ndim)))).mean(0)
            best=int(np.argmin(errors));hard=np.eye(len(POOL))[best]
            loo=[]
            for b in range(8):
                sel=blocks!=b;w,_=weights_fit(pred[sel],truth[sel],blocks[sel],'mean');loo.append(w)
            pol[sc][str(eps)]=dict(trust_method=trust,trust_choice=next(c for c in TRUST if 'trust_'+c['id']==trust),
                mean_weights=wm,robust_weights=wr,uniform_weights=np.ones(len(POOL))/len(POOL),hard_weights=hard,hard_method=POOL[best],mean_diagnostic=dm,robust_diagnostic=dr,
                leave_one_block_weight_min=np.min(loo,axis=0),leave_one_block_weight_max=np.max(loo,axis=0),
                calibration_only=True)
    save(OUT/'chosen.json',dict(policies=pol,pool=POOL,locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),target_metrics_inspected=False))
    print(json.dumps(pol,indent=2,default=d.p.json_default),flush=True)

def prepare_remaining():
    from data_and_prior import episode
    check();assert (OUT/'chosen.json').exists();contract=read(OUT/'contract.json');ds={};assets={}
    for case in cases('remaining'):
        sc,se,b,eps=case;dst=src('remaining',case)
        if dst.exists():continue
        if sc not in ds:ds[sc]=d.p.scene_data(sc)
        data=ds[sc]
        if (sc,se) not in assets:assets[sc,se]=d.c.public_assets(sc,se,data)
        net,R,pvar,errors=assets[sc,se];start=contract['remaining_starts'][sc][b]
        truth,mu=episode(data,net,start);world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
        event_seed=1500000+se+23*b;coins=1600000+se+41*b+int(eps)*301
        rec=d.p.draw_records(truth,mu,data,world,event_seed)
        p,_=d.p.GENERALIZED_ENCODE(rec,mu,data,R,world,coins,'comp','residual')
        p.update(mu=mu,truth=truth,R=R,pvar=pvar,errors=errors,start=np.array(start),lo=data['lo'],hi=data['hi'],
            counts6=d.encode(rec,mu,R,eps,coins,bins=2),event_seed=np.array(event_seed),codec_seed=np.array(coins))
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst,**p)
    save(OUT/'remaining_packet_completion.json',dict(cases=96,complete=True,policy_sha256=t.sha(OUT/'chosen.json')))
    print('PREPARED 96 remaining cases after policy freeze',flush=True)

def evaluate(phase,chunk,chunks):
    check();pol=read(OUT/'chosen.json')['policies'];pp=read(OUT/'previous_chosen.json')['policies']
    orig=read(q.ORIGINAL/'chosen.json')['policies'];cp=read(q.OUT/'controls_chosen.json')['policies'];rpol=read(q.OUT/'chosen.json')['policies']
    for i,case in list(enumerate(cases(phase)))[chunk::chunks]:
        sc,se,b,eps=case;dst=OUT/f'{phase}_results'/f'{q.label(case)}.json'
        if dst.exists():continue
        p=packet(src(phase,case));z=u.design(p,eps);preds={};diags={};policy=pol[sc][str(eps)]
        if phase!='remaining':
            preds.update({k:v for k,v in packet(q.OUT/f'controls_{phase}'/f'{q.label(case)}.npz').items() if k not in ['truth','Scalar-D4']})
            preds.update({k:v for k,v in packet(q.OUT/f'{phase}_results'/f'{q.label(case)}.npz').items() if k!='truth'})
        else:
            args=[p[k] for k in ['counts','mu','rad','centers','ng','pvar']]
            preds['our'],diags['our']=d.p.fitted_model(sc,*args,eps,list(p['views']),p['errors'],d.p.MODEL,alpha=0.,seed=se,steps=160)
            preds['GLS'],diags['GLS']=d.c.gls(sc,p,eps,orig[sc][str(eps)]['GLS'])
            preds['Scalar-D10'],diags['Scalar-D10']=d.c.scalar(p,eps,orig[sc][str(eps)]['Scalar-D10'],'Scalar-D10')
            preds['Scalar-D6'],diags['Scalar-D6']=d.scalar(p,p['counts6'],eps,cp[sc][str(eps)]['Scalar-D6'])
            preds[t.METHOD],_,diags[t.METHOD]=t.fit(z,cp[sc][str(eps)][t.METHOD])
            for name in ['candidate','candidate_NLL','historical','separated','without_trend','full_history_same']:
                preds[name],diags[name]=q.fit(z,rpol[sc][str(eps)][name],eps)
        for name in ['previous_GLS','previous_NLL']:
            if name not in preds:preds[name],diags[name]=previous_fit(z,pp[sc][str(eps)][name],eps)
        for choice in TRUST:
            name='trust_'+choice['id']
            if choice['base']=='candidate' and choice['cap'] is None:preds[name]=preds['candidate']
            else:preds[name],diags[name]=trust_fit(p,eps,choice,base_configs(sc,eps)[choice['base']])
        preds={name:clamp(pr,p) for name,pr in preds.items()};preds['trust_selected']=preds[policy['trust_method']]
        stack=np.array([preds[n] for n in POOL])
        for name,key in [('public_stack','mean_weights'),('robust_stack','robust_weights'),('uniform_pool','uniform_weights'),('public_single','hard_weights')]:
            preds[name]=np.einsum('k,k...->...',policy[key],stack)
        # Targets are touched only here, after all prediction algorithms finish.
        rows=[dict(method=name,metrics=t.metric(pr,p['truth']),diagnostic=diags.get(name)) for name,pr in preds.items()]
        truth=p['truth'];R=p['rad'][:,:,0];bias=p['errors'].mean(0);sd=np.sqrt(np.maximum(np.mean((p['errors']-bias[None])**2,0),.03))
        coverage={}
        for k in [1.,2.,4.]:
            low=np.maximum(p['lo'][:,None,None],p['mu']+np.minimum(-R[...,None],bias-k*sd))
            high=np.minimum(p['hi'][:,None,None],p['mu']+np.maximum(R[...,None],bias+k*sd))
            oracle=np.clip(truth,low,high)
            coverage[str(k)]=dict(outside_fraction=float(np.mean((truth<low)|(truth>high))),oracle_rmse=t.metric(oracle,truth)['rmse'])
        save(dst,dict(case=case,phase=phase,results=rows,coverage=coverage,policy_sha256=t.sha(OUT/'chosen.json'),source_sha256=t.sha(src(phase,case))))
        np.savez_compressed(dst.with_suffix('.npz'),truth=truth,**preds)
        print(phase.upper(),i,q.label(case),'methods',len(preds),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','old-public','select-old','validate','public','select','prepare','matched','extra','remaining'])
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='old-public':old_public(a.chunk,a.chunks)
    elif a.mode=='select-old':select_old()
    elif a.mode=='validate':validate()
    elif a.mode=='public':public_new(a.chunk,a.chunks)
    elif a.mode=='select':select_new()
    elif a.mode=='prepare':prepare_remaining()
    else:evaluate(a.mode,a.chunk,a.chunks)
