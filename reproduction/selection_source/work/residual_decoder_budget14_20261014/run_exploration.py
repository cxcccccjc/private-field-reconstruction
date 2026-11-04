"""Budget 1/4 decoder research; original paper and all retained rows are read-only.

Public selection and inference are separated. The latter sees an explicit
allowlist and never a target. Losses use the exact clipped D10 observation law.
"""
from pathlib import Path
import argparse, importlib.util, sys, time, os, json, shutil
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sp = importlib.util.spec_from_file_location('old_exact_decoder', ROOT/'work/residual_decoder_upgrade_20261014/run_exact_extension.py')
e = importlib.util.module_from_spec(sp); sys.modules[sp.name] = e; sp.loader.exec_module(e)
u, np, t, d, m = e.u, e.np, e.t, e.d, e.m
from scipy.optimize import minimize, linprog
OUT = ROOT/'outputs/residual_decoder_budget14_20261014'
ORIGINAL = ROOT/'outputs/residual_minimal_controls_20261013'
SCENES = ['beijing', 'metro', 'occupancy']
EPS = [1., 4.]
D1 = np.diff(np.eye(8), axis=0)
ONE = np.ones(8)
# All candidates fixed before public/test evaluation. GLS is the design loss;
# swapping the final selected configuration to NLL is a controlled replacement.
CANDIDATES = []
for prior in ['historical', 'separated', 'level']:
    for eta in [.25, 4.]:
        for structure in ['residual_d2', 'field_d2', 'field_d1']:
            for tau in [.001, .003, .03]:
                CANDIDATES.append(dict(id=f'{prior}_{structure}_e{eta:g}_t{tau:g}',
                    prior=prior, structure=structure, eta=eta, tau=tau, loss='gls'))
BY_ID = {c['id']: c for c in CANDIDATES}
GROUPS = ['candidate', 'historical', 'separated', 'level', 'residual_d2', 'field_d2', 'field_d1']

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p, x):
    p = Path(p); assert p.resolve().is_relative_to(OUT.resolve())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, default=d.p.json_default), encoding='utf-8')
def cases(phase):
    return [[sc, se, b, eps] for sc in SCENES for eps in EPS
            for se in ([211,307] if phase=='public' else [101,211])
            for b in range(8 if phase=='public' else 20 if phase=='matched' else 10)]
def label(case): return d.label(case)
def source(phase, case):
    sc,se,b,eps=case
    if phase=='extra': return OUT/'extra_packets'/f'{label(case)}.npz'
    return ORIGINAL/f'{"test" if phase=="matched" else "public"}_packets'/f'{sc}_{se}_{b}_{0 if eps==4 else 3}.npz'

def register():
    origfiles=[source(ph,c) for ph in ['public','matched'] for c in cases(ph)]
    paper=ROOT/'outputs/manuscript_signed_v2_20261014'
    origfiles += [p for p in paper.rglob('*') if p.is_file() and p.suffix in ['.tex','.pdf','.bib']]
    c=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        task='Explore reconstruction at epsilon 1 and 4 without changing the retained public deep predictor, residual acquisition, complementary cohorts or complete-event D10 randomizer.',
        conditions=dict(N=2048,rho=.6,alpha=0,eps=EPS,query_nodes=8,windows=8,cohort_sizes=[1024,1024]),
        candidates=CANDIDATES,public_cases=cases('public'),matched_cases=cases('matched'),extra_cases=cases('extra'),
        selection='Minimum mean NRMSE over 8 preceding public blocks x 2 repetitions, per scene/budget/group. Lexical id tie-break. No target-based policy switch.',
        historical_prior='eta/(2N) (F-mu-b)^T Sigma^-1 (F-mu-b); covariance as in the previous upgrade.',
        separated_prior='Project historical precision off the constant vector: Q=P-P11^TP/(1^TP1). Penalize shape errors with eta Q, and give the final field mean a weak zero-mean normalized-field ridge of strength 1/(2N). This permits a common bias shift without discarding the shape prior.',
        level_prior='eta/(16N) ||F||_2^2, centered on the training-standardized field zero, matching the retained nodal level-ridge convention.',
        structures='L1 first differences of F/R, second differences of F/R, or second differences of (F-mu)/R. No cross-window coupling or future-window information.',
        loss='GLS of four signed active frequencies per cohort, using the exact clipped response and fixed public-initialization covariance. Same-configuration NLL is a replacement control.',
        solver='Analytic-gradient epigraph SLSQP, three deterministic public starts, objective-only choice, physical bounds only. Nonconvex: local stationarity diagnostics are not global-optimum certificates.',
        controls='Retained our, independently public-selected GLS, Scalar-D10, Scalar-D4. Scalar-D6 and pure Trend get epsilon-1 public selection; epsilon-4 results reused. Ablations retain chosen hyperparameters except the named removal.',
        inference_allowlist=u.ALLOWLIST, extra_starts=read(u.OUT/'contract.json')['extra_starts'],
        extra_note='Same 10 supplementary target blocks as preceding epsilon2/4 research. They have already been observed and are transfer checks, not blind holdout.',
        independence='Benchmark-informed exploratory mechanism development. Public calibration excludes target fields. Original test blocks are not new or untouched.',
        privacy='Deterministic/randomized post-processing of existing reports preserves event-level epsilon-LDP conditional on independent public context. No extra acquisition, communication or privacy composition.',
        source_hashes={str(Path(p).relative_to(ROOT)):t.sha(p) for p in [__file__,e.__file__,u.__file__,t.__file__,d.__file__]},
        retained_hashes={str(p.relative_to(ROOT)):t.sha(p) for p in origfiles})
    dst=OUT/'contract.json'
    if dst.exists(): c['created_utc']=read(dst)['created_utc']; assert c==read(dst)
    else: save(dst,c)
    print('REGISTERED',len(CANDIDATES),'candidates',len(cases('public'))*len(CANDIDATES),'public fits',flush=True)

def check():
    c=read(OUT/'contract.json')
    assert all(t.sha(ROOT/p)==h for p,h in c['source_hashes'].items())

def make_window(z,i,c,eps):
    w=e.make_window(z,i,dict(loss=c['loss'],eta=0.,frame='residual',tau=c['tau']),eps)
    R=float(z['R'].ravel()[i]); mu=z['mu'].reshape(-1,8)[i]; B=z['prior_P'][i]
    center=z['prior_center'][i]; mode=c['prior']; eta=c['eta']
    if mode=='historical':
        P=eta*B; rhs=P@center
    elif mode=='separated':
        v=B@ONE; Q=B-np.outer(v,v)/float(ONE@v)
        L=R*R/(64*u.N)*np.outer(ONE,ONE)
        P=eta*Q+L; rhs=eta*Q@center-L@(mu/R)
    elif mode=='level':
        P=eta*R*R/(8*u.N)*np.eye(8); rhs=-P@(mu/R)
    else: raise ValueError(mode)
    w['P']=P; w['center']=np.linalg.solve(P,rhs)
    w['D']=D1 if c['structure']=='field_d1' else t.D2
    w['h']=w['D']@(mu/R) if c['structure'].startswith('field') else np.zeros(len(w['D']))
    w['muR']=mu/R; w['historical_center']=center
    return w

def smooth(w,x): return e.smooth(w,x)

def stationarity(w,x):
    D=w['D']; h=w['h']; tau=w['tau']; lo=w['lower']; hi=w['upper']; k=len(D)
    _,g=smooth(w,x); y=np.r_[x,abs(D@x+h)]; grad=np.r_[g,np.full(k,tau)]
    E=np.r_[np.c_[-D,np.eye(k)],np.c_[D,np.eye(k)]]
    caps=np.maximum(abs(np.maximum(D,0)@hi+np.minimum(D,0)@lo+h),
                    abs(np.maximum(D,0)@lo+np.minimum(D,0)@hi+h))+1e-8
    bounds=list(zip(lo,hi))+[(0.,v) for v in caps]
    lp=linprog(grad,A_ub=-E,b_ub=np.r_[-h,h],bounds=bounds,method='highs')
    assert lp.success
    return max(0.,float(grad@y-lp.fun))

def solve(w, quick=False):
    D=w['D'];h=w['h'];tau=w['tau'];lo=w['lower'];hi=w['upper'];k=len(D)
    caps=np.maximum(abs(np.maximum(D,0)@hi+np.minimum(D,0)@lo+h),
                    abs(np.maximum(D,0)@lo+np.minimum(D,0)@hi+h))+1e-8
    bounds=list(zip(lo,hi))+[(0.,float(v)) for v in caps]
    E=np.r_[np.c_[-D,np.eye(k)],np.c_[D,np.eye(k)]];offset=np.r_[-h,h]
    def obj(y):
        val,g=smooth(w,y[:8]);return u.N*(val+tau*y[8:].sum()),u.N*np.r_[g,np.full(k,tau)]
    constraints=[dict(type='ineq',fun=lambda y:E@y+offset,jac=lambda y:E)]
    totalcenter=w['muR']+w['historical_center']
    starts=[np.clip(w['historical_center'],lo,hi),np.clip(np.zeros(8),lo,hi),
            np.clip(np.full(8,totalcenter.mean())-w['muR'],lo,hi)]
    unique=[]
    for x0 in starts:
        if not any(np.max(abs(x0-v))<1e-8 for v in unique): unique.append(x0)
    sols=[]
    for x0 in unique:
        y0=np.r_[x0,abs(D@x0+h)]
        sol=minimize(obj,y0,jac=True,bounds=bounds,method='SLSQP',constraints=constraints,
                     options=dict(ftol=1e-10,maxiter=500))
        x=sol.x[:8]; val=smooth(w,x)[0]+tau*abs(D@x+h).sum()
        if np.max(abs(x-np.clip(x,lo,hi)))<1e-7 and np.isfinite(val):
            sols.append((float(val),x.copy(),bool(sol.success),int(sol.nit)))
        initval=smooth(w,x0)[0]+tau*abs(D@x0+h).sum()
        sols.append((float(initval),x0.copy(),False,0))
    sols.sort(key=lambda v:v[0]);value,x,success,nit=sols[0]
    gap=stationarity(w,x)
    # Resolve ill-conditioning without changing the objective or consulting truth.
    if gap>2e-5:
        for scale in [1.,128.]:
            def scaled(y):
                val,g=obj(y);return val*scale/u.N,g*scale/u.N
            sol=minimize(scaled,np.r_[x,abs(D@x+h)],jac=True,bounds=bounds,method='SLSQP',constraints=constraints,
                         options=dict(ftol=1e-13,maxiter=800))
            xx=sol.x[:8];vv=smooth(w,xx)[0]+tau*abs(D@xx+h).sum()
            if vv<=value+1e-12:
                x=xx;value=float(vv);success=bool(sol.success);nit+=int(sol.nit);gap=stationarity(w,x)
            if gap<=2e-5:break
    assert np.isfinite(x).all() and (x>=lo-1e-7).all() and (x<=hi+1e-7).all()
    return x,dict(objective=value,stationarity_gap=gap,success=success,iterations=nit,
        starts=len(unique),outside_range=float(np.mean(abs(x)>1+1e-8)),
        active_bends=int(np.sum(abs(D@x+h)>1e-5)),global_optimum_claimed=False)

def fit(z,c,eps):
    start=time.perf_counter();xs=[];diags=[]
    for i in range(len(z['a'])):
        xx,diag=solve(make_window(z,i,c,eps));xs.append(xx);diags.append(diag)
    pred=z['mu']+z['R'][...,None]*np.array(xs).reshape(z['shape'])
    pred=np.clip(pred,z['lo'][:,None,None],z['hi'][:,None,None])
    return pred,dict(seconds=time.perf_counter()-start,windows=diags,
        maximum_stationarity_gap=max(v['stationarity_gap'] for v in diags))

def validate():
    check();rng=np.random.default_rng(202610141);rows=[]
    for sc in SCENES:
        for eps in EPS:
            packet=d.c.s.load_npz(source('public',[sc,211,0,eps]));z=u.design(packet,eps)
            poison=dict(packet,truth=np.full_like(packet['truth'],1e20));z2=u.design(poison,eps)
            for key in ['a','B','freq','prior_P','prior_center','gls_H','gls_lin']:
                assert np.array_equal(z[key],z2[key])
            for prior in ['historical','separated','level']:
                c=dict(prior=prior,structure='field_d1',eta=.25,tau=.003,loss='gls')
                w=make_window(z,0,c,eps);x=rng.uniform(-2,2,8);delta=1e-6
                p,J=e.exact_law(x,w['a'],w['weights'],eps)
                assert abs(p.reshape(2,10).sum(1)-1).max()<1e-12
                assert p.min()>=1/(np.exp(eps)+9)-1e-12
                _,g=smooth(w,x)
                num=np.array([(smooth(w,x+delta*np.eye(8)[j])[0]-smooth(w,x-delta*np.eye(8)[j])[0])/(2*delta) for j in range(8)])
                err=float(abs(g-num).max());assert err<1e-7
                if prior=='separated':
                    B=z['prior_P'][0];v=B@ONE;Q=B-np.outer(v,v)/(ONE@v)
                    assert np.max(abs(Q@ONE))<1e-12 and np.linalg.eigvalsh(Q).min()>-1e-12
                assert np.linalg.eigvalsh(w['P']).min()>0
                started=time.perf_counter();_,diag=solve(w)
                rows.append(dict(scene=sc,eps=eps,prior=prior,gradient_error=err,seconds=time.perf_counter()-started,**diag))
    save(OUT/'mechanism_checks.json',dict(status='PASS',checks=rows,target_excluded=True,
         exact_law='Inherited analytic clipped expectation verified against original Torch law; new objective finite-difference gradients checked.',
         privacy='No new release; post-processing only.',nonconvex_solver=True))
    print('VALIDATED; max gradient error',max(v['gradient_error'] for v in rows),'seconds per window',np.mean([v['seconds'] for v in rows]),flush=True)

def run_public(chunk,chunks):
    check();assert read(OUT/'mechanism_checks.json')['status']=='PASS'
    for i,case in list(enumerate(cases('public')))[chunk::chunks]:
        dst=OUT/'public_results'/f'{label(case)}.json'
        if dst.exists():continue
        packet=d.c.s.load_npz(source('public',case));z=u.design(packet,case[3]);rows=[];preds=[]
        for c in CANDIDATES:
            pred,diag=fit(z,c,case[3]);rows.append(dict(choice=c,metrics=t.metric(pred,packet['truth']),diagnostic=diag));preds.append(pred)
        save(dst,dict(case=case,results=rows));np.savez_compressed(dst.with_suffix('.npz'),predictions=np.array(preds))
        print('PUBLIC',i,label(case),'fits',len(rows),flush=True)
    save(OUT/f'public_worker_{chunk}.json',dict(complete=True))

def eligible(c,group):return group=='candidate' or c['prior']==group or c['structure']==group
def select():
    import pandas as pd
    check();rows=[]
    for case in cases('public'):
        rr=read(OUT/'public_results'/f'{label(case)}.json');assert len(rr['results'])==len(CANDIDATES)
        for v in rr['results']:
            rows.append(dict(scene=case[0],eps=case[3],seed=case[1],block=case[2],candidate=v['choice']['id'],**v['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'public_metrics.csv',index=False)
    scores=df.groupby(['scene','eps','candidate']).agg(rmse=('rmse','mean'),mae=('mae','mean'),n=('rmse','size')).reset_index()
    assert (scores.n==16).all();scores.to_csv(OUT/'public_scores.csv',index=False);pol={}
    for (sc,eps),sub in scores.groupby(['scene','eps']):
        pp={}
        for group in GROUPS:
            sel=sub[sub.candidate.map(lambda k:eligible(BY_ID[k],group))].sort_values(['rmse','candidate']).iloc[0]
            pp[group]=BY_ID[sel.candidate]
        # Fixed-parameter controls isolate the loss and each structural component.
        pp['candidate_NLL']=dict(pp['candidate'],loss='nll',id=pp['candidate']['id']+'_nll')
        pp['without_trend']=dict(pp['candidate'],tau=0.,id=pp['candidate']['id']+'_notrend')
        pp['full_history_same']=dict(pp['candidate'],prior='historical',id=pp['candidate']['id']+'_fullhistory')
        pol.setdefault(sc,{})[str(eps)]=pp
    save(OUT/'chosen.json',dict(public_only=True,policies=pol,locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps({sc:{ep:p['candidate'] for ep,p in q.items()} for sc,q in pol.items()},indent=2),flush=True)

def run_test(phase,chunk,chunks):
    check();pol=read(OUT/'chosen.json')['policies'];phash=t.sha(OUT/'chosen.json')
    for i,case in list(enumerate(cases(phase)))[chunk::chunks]:
        dst=OUT/f'{phase}_results'/f'{label(case)}.json'
        if dst.exists():continue
        packet=d.c.s.load_npz(source(phase,case));z=u.design(packet,case[3]);cache={};rows=[];preds={}
        for name,c in pol[case[0]][str(case[3])].items():
            key=tuple(c[k] for k in ['prior','structure','eta','tau','loss'])
            if key not in cache:cache[key]=fit(z,c,case[3])
            pred,diag=cache[key];preds[name]=pred;rows.append(dict(method=name,choice=c,metrics=t.metric(pred,packet['truth']),diagnostic=diag))
        save(dst,dict(case=case,phase=phase,results=rows,policy_sha256=phash,packet_sha256=t.sha(source(phase,case))))
        np.savez_compressed(dst.with_suffix('.npz'),truth=packet['truth'],**preds)
        print(phase.upper(),i,label(case),'unique',len(cache),flush=True)
    save(OUT/f'{phase}_worker_{chunk}.json',dict(complete=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','validate','public','select','matched','extra'])
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='validate':validate()
    elif a.mode=='public':run_public(a.chunk,a.chunks)
    elif a.mode=='select':select()
    else:run_test(a.mode,a.chunk,a.chunks)
