"""Publicly selected convex decoder upgrades; retained manuscript is read-only.

Only report counts and frozen public quantities enter the decoder. Targets are
used by the separate evaluation layer after a fit, never by the objectives.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('frozen_trend', ROOT/'work/residual_trend_filter_20261014/run_trend.py')
t = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t
spec.loader.exec_module(t)
np, d, m = t.np, t.d, t.m
from scipy.optimize import minimize, linprog
OUT = ROOT/'outputs/residual_decoder_upgrade_20261014'
SCENES = d.SCENES
N = 2048
ETA = [0., .25, 1., 4., 16.]
CANDIDATES = []
for loss in ['nll', 'gls']:
    for eta in ETA:
        for frame in ['residual', 'field']:
            taus = [None, .03, .01, .003, .001, .0003, 0.] if frame == 'residual' else [1., .03, .01, .003, .001, .0003]
            for tau in taus:
                tag = 'affine' if tau is None else f'{tau:g}'
                CANDIDATES.append(dict(id=f'{loss}_{frame}_e{eta:g}_t{tag}', loss=loss, eta=eta, frame=frame, tau=tau))
BY_ID = {v['id']: v for v in CANDIDATES}
GROUPS = ['upgrade', 'upgrade_NLL', 'upgrade_GLS', 'no_public_prior', 'no_trend', 'residual_penalty', 'field_penalty']
ALLOWLIST = ['counts', 'mu', 'rad', 'centers', 'ng', 'views', 'errors', 'lo', 'hi']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=d.p.json_default), encoding='utf-8')


def register():
    datasets = {sc: d.p.scene_data(sc) for sc in SCENES}
    extra = {}
    for sc, data in datasets.items():
        occupied = set(j for start in d.p.SPLIT[sc]['starts'] for j in range(start, start+8))
        available = []
        for start in range(data['ve']+8, len(data['y'])-7):
            target = set(range(start, start+8))
            if not (target & occupied):
                available.append(start)
                occupied |= target
        assert len(available) >= 10, (sc, available)
        extra[sc] = [available[i] for i in np.linspace(0, len(available)-1, 10, dtype=int)]
    old_paths = [d.source_packet(ph, case) for ph in ['public', 'test'] for case in d.cases(ph)]
    old_paths += [t.OUT/'analysis/summary_all_six.csv', t.OUT/'chosen.json']
    old_paths += [ROOT/'outputs/manuscript_signed_v2_20261014'/name for name in ['main.pdf', 'appendix.pdf'] if (ROOT/'outputs/manuscript_signed_v2_20261014'/name).exists()]
    contract = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        purpose='Explore decoder-only upgrades; do not replace retained our or manuscript.',
        unchanged='Public neural forecast, residual center/radius, D10 encoder, two cohorts, complete-event epsilon-LDP, existing test packets and comparison predictions.',
        condition=dict(N=N, rho=.6, alpha=0., epsilons=[2.,4.], query_nodes=8, windows=8),
        candidates=CANDIDATES, public_cases=d.cases('public'), matched_cases=d.cases('test'),
        public_candidate_fits=96*len(CANDIDATES),
        selection='Mean public episode NRMSE over 8 preceding blocks x 2 repetitions per scene/budget; ID breaks ties. Lock all group policies before test.',
        groups=GROUPS, eta=ETA,
        prior='Historical public truth-minus-forecast mean b; centered within-window 8x8 covariance, 0.5 empirical + 0.5 diag(max(E residual^2,0.03)) + 0.003 I. Objective eta/(2N)*(R*x-b)^T inv(Sigma)*(R*x-b).',
        trend='Residual frame: ||D2*x||_1; field frame: ||D2*(x+mu/R)||_1. Field regularization suppresses bends in reconstructed physical values while acquisition remains residual-only. No cross-window penalty.',
        gls='Four active signed frequencies per cohort; fixed full covariance diag(pair probabilities)-signed_mean outer product at clipped public b/R initialization. Loss 0.5 sum_g (ng/N)*e_g^T inv(Vg)*e_g. Null pair affects clock but not signed signal.',
        convexity='Conditional on frozen report-only clock, positive affine category law on x in [-1,1]^8. PSD GLS and public quadratic terms; shifted L1 is convex. eta>0 yields strong convexity. This is conditional optimization, not guaranteed predictive improvement.',
        inference_allowlist=ALLOWLIST,
        solver='Analytic gradients; convex epigraph SLSQP or L-BFGS-B limits; independent HiGHS first-order lower bound. Normalized objective gap <=2e-7 per accepted window.',
        extra_starts=extra, extra_rule='Greedy nonoverlapping 8-window targets after ve+8, excluding all original 20 target blocks; select ten evenly over that list. No target values used. Two repetitions, same frozen policies. New relative to this matched comparison, not claimed never used elsewhere in project.',
        extra_seeds=[101,211], extra_candidate_fits=120,
        design_status='Exploratory mechanism design informed by previously observed matched tests. Additional blocks assess transfer; neither benchmark is a new dataset or blind external replication.',
        privacy_scope='Post-processing preserves the original complete-event event-level epsilon-LDP; no added report, privacy budget or communication. Public calibration must be independent of protected events. Accuracy experiment is alpha=0, not a poisoning robustness result.',
        source_hashes={str(Path(__file__).relative_to(ROOT)):t.sha(__file__),str(Path(t.__file__).relative_to(ROOT)):t.sha(t.__file__)},
        old_hashes={str(path.relative_to(ROOT)):t.sha(path) for path in old_paths})
    dest=OUT/'contract.json'
    if dest.exists():
        old=read(dest);contract['created_utc']=old['created_utc'];assert old==contract
    else:
        save(dest,contract)
    print('REGISTERED',len(CANDIDATES),'candidates;',contract['public_candidate_fits'],'public fits; extra',extra,flush=True)


def check_sources():
    assert all(t.sha(ROOT/k)==v for k,v in read(OUT/'contract.json')['source_hashes'].items())


def design(packet, eps):
    # Reconstruct an allowlisted dictionary before delegating any computations.
    inp={k:packet[k] for k in ALLOWLIST}
    z=t.design(inp,eps)
    errors=inp['errors'];bias=errors.mean(axis=0);centered=errors-bias[None]
    empirical=np.einsum('ecti,ectj->ctij',centered,centered)/len(errors)
    diag=np.maximum(np.mean(centered**2,axis=0),.03)
    cov=.5*empirical+.5*diag[...,None]*np.eye(8)+.003*np.eye(8)
    precision=np.linalg.inv(cov)
    R=z['R'];z['prior_center']=(bias/R[...,None]).reshape(-1,8)
    z['prior_P']=(precision*R[...,None,None]**2/N).reshape(-1,8,8)
    z['field_h']=(z['mu']/R[...,None]).reshape(-1,8)@t.D2.T
    z['prior_mineig']=float(np.linalg.eigvalsh(cov).min())
    A=z['a'].reshape(-1,2,10);B=z['B'].reshape(-1,2,10,8)
    f=z['freq'].reshape(-1,2,10)
    fraction=np.asarray(inp['ng'])/np.sum(inp['ng'])
    x0=np.clip(z['prior_center'],-1,1)
    p0=A+np.einsum('ngji,ni->ngj',B,x0)
    s=p0[...,:8:2]+p0[...,1:8:2]
    signed=p0[...,:8:2]-p0[...,1:8:2]
    covariance=s[...,None]*np.eye(4)-signed[...,None]*signed[...,None,:]
    V=np.linalg.inv(covariance)
    G=B[...,:8:2,:]-B[...,1:8:2,:]
    empirical_signed=(f[...,:8:2]-f[...,1:8:2])/fraction[None,:,None]
    H=np.einsum('ngki,ngkl,nglj,g->nij',G,V,G,fraction)
    lin=-np.einsum('ngki,ngkl,ngl,g->ni',G,V,empirical_signed,fraction)
    assert np.max(abs(A[...,:8:2]-A[...,1:8:2]))<1e-14
    z.update(gls_H=H,gls_lin=lin,gls_mineig=float(np.linalg.eigvalsh(covariance).min()),
             gls_parts=dict(V=V,G=G,observed=empirical_signed,fraction=fraction))
    return z


def window(z,i,choice):
    return dict(a=z['a'][i],B=z['B'][i],f=z['freq'][i],H=z['gls_H'][i],lin=z['gls_lin'][i],
                P=z['prior_P'][i]*choice['eta'],center=z['prior_center'][i],
                h=z['field_h'][i] if choice['frame']=='field' else np.zeros(6),
                loss=choice['loss'],tau=choice['tau'])


def smooth(w,x):
    if w['loss']=='nll':
        val,grad=t.loss_grad(w['a'],w['B'],w['f'],x)
    else:
        val=float(.5*x@w['H']@x+w['lin']@x)
        grad=w['H']@x+w['lin']
    residual=x-w['center'];pr=w['P']@residual
    return val+.5*float(residual@pr),grad+pr


def certificate(w,x):
    _,g=smooth(w,x);tau=w['tau']
    if tau is None:
        H=np.c_[1-m.GRID,m.GRID]
        return max(0.,float(g@x+abs(H.T@g).sum()))
    if tau==0:
        return max(0.,float(g@x+abs(g).sum()))
    h=w['h'];y=np.r_[x,abs(t.D2@x+h)];grad=np.r_[g,np.full(6,tau)]
    bounds=[(-1.,1.)]*8+[(0.,float(4+abs(v))) for v in h]
    oracle=linprog(grad,A_ub=-t.EPIGRAPH,b_ub=np.r_[-h,h],bounds=bounds,method='highs',
                   options=dict(dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9))
    assert oracle.success,oracle.message
    return max(0.,float(grad@y-oracle.fun))


def solve(w,initial=None):
    x0=np.zeros(8) if initial is None else np.clip(initial,-1,1)
    tau=w['tau'];h=w['h']
    if tau is None:
        assert np.max(abs(h))==0
        H=np.c_[1-m.GRID,m.GRID]
        def obj(v):
            val,g=smooth(w,H@v)
            return val,H.T@g
        sol=minimize(obj,[x0[0],x0[-1]],jac=True,bounds=[(-1.,1.)]*2,method='L-BFGS-B',
                     options=dict(ftol=1e-15,gtol=1e-11,maxiter=1000,maxls=40))
        x=H@sol.x
    elif tau==0:
        sol=minimize(lambda x:smooth(w,x),x0,jac=True,bounds=t.BOUNDS[:8],method='L-BFGS-B',
                     options=dict(ftol=1e-15,gtol=1e-11,maxiter=1000,maxls=40))
        x=sol.x
    else:
        bounds=[(-1.,1.)]*8+[(0.,float(4+abs(v))) for v in h]
        offset=np.r_[-h,h]
        def obj(y):
            val,g=smooth(w,y[:8])
            return val+tau*y[8:].sum(),np.r_[g,np.full(6,tau)]
        sol=minimize(obj,np.r_[x0,abs(t.D2@x0+h)],jac=True,bounds=bounds,method='SLSQP',
                     constraints=[dict(type='ineq',fun=lambda y:t.EPIGRAPH@y+offset,jac=lambda y:t.EPIGRAPH)],
                     options=dict(ftol=1e-12,maxiter=1000))
        x=sol.x[:8]
    gap=certificate(w,x)
    if gap>2e-7 and tau is not None:
        bounds=[(-1.,1.)]*8+[(0.,float(4+abs(v))) for v in h]
        offset=np.r_[-h,h]
        for scale in [2048.,128.,8192.,1.]:
            def obj(y):
                val,g=smooth(w,y[:8])
                return scale*(val+tau*y[8:].sum()),scale*np.r_[g,np.full(6,tau)]
            sol=minimize(obj,np.r_[x,abs(t.D2@x+h)],jac=True,bounds=bounds,method='SLSQP',
                         constraints=[dict(type='ineq',fun=lambda y:t.EPIGRAPH@y+offset,jac=lambda y:t.EPIGRAPH)],
                         options=dict(ftol=1e-14,maxiter=2000))
            x=sol.x[:8];gap=certificate(w,x)
            if gap<=2e-7:break
    # At large L1 weights, epigraph slack at a kink can dominate the certificate.
    # Polish the same objective on its current face; accept only if the global
    # certificate verifies the result, never merely because this face is optimal.
    if gap>2e-7 and tau is not None and tau>0:
        best=(gap,x.copy(),sol)
        for threshold in [1e-5,1e-7,1e-9]:
            curvature=t.D2@x+h;active=abs(curvature)<threshold
            signs=np.sign(curvature[~active]);constraints=[]
            if active.any():
                A=t.D2[active];b=h[active]
                constraints.append(dict(type='eq',fun=lambda v,A=A,b=b:A@v+b,jac=lambda v,A=A:A))
            if (~active).any():
                A=signs[:,None]*t.D2[~active];b=signs*h[~active]
                constraints.append(dict(type='ineq',fun=lambda v,A=A,b=b:A@v+b,jac=lambda v,A=A:A))
            linear=tau*(signs@t.D2[~active])
            for scale in [1.,2048.]:
                def face_obj(v):
                    val,g=smooth(w,v)
                    return scale*(val+linear@v),scale*(g+linear)
                polished=minimize(face_obj,x,jac=True,bounds=t.BOUNDS[:8],method='SLSQP',constraints=constraints,
                                   options=dict(ftol=1e-14,maxiter=2000))
                candidate=polished.x;newgap=certificate(w,candidate)
                if newgap<best[0]:best=(newgap,candidate.copy(),polished)
                if newgap<=2e-7:break
            gap,x,sol=best
            if gap<=2e-7:break
    assert gap<=2e-7,(w['loss'],tau,gap,sol.message)
    assert np.max(abs(x))<=1+1e-8
    val=smooth(w,x)[0]+(tau*np.sum(abs(t.D2@x+h)) if tau is not None else 0.)
    return x,dict(gap=gap,objective=float(val),iterations=int(sol.nit),success=bool(sol.success),
                  penalty_curvature=float(abs(t.D2@x+h).sum()),bound_fraction=float(np.mean(abs(x)>1-1e-6)))


def fit(z,choice,initial=None):
    began=time.perf_counter();xs=[];diags=[]
    for i in range(len(z['a'])):
        x,diag=solve(window(z,i,choice),None if initial is None else initial[i]);xs.append(x);diags.append(diag)
    xs=np.array(xs);pred=z['mu']+z['R'][...,None]*xs.reshape(z['shape'])
    pred=np.clip(pred,z['lo'][:,None,None],z['hi'][:,None,None])
    return pred,xs,dict(seconds=time.perf_counter()-began,maximum_gap=max(v['gap'] for v in diags),
                       windows=diags,prior_mineig=z['prior_mineig'],gls_mineig=z['gls_mineig'])


def validate():
    check_sources();rng=np.random.default_rng(20261014);checks=[]
    for sc in SCENES:
        for eps in [2.,4.]:
            packet=d.c.s.load_npz(d.source_packet('public',[sc,211,0,eps]));z=design(packet,eps)
            assert z['prior_mineig']>=.018-1e-12 and z['gls_mineig']>0
            x=rng.uniform(-.8,.8,8);delta=1e-6
            gradient_error=[]
            for loss in ['nll','gls']:
                choice=dict(loss=loss,eta=4.,frame='field',tau=.003);w=window(z,0,choice)
                _,g=smooth(w,x)
                numeric=np.array([(smooth(w,x+delta*np.eye(8)[j])[0]-smooth(w,x-delta*np.eye(8)[j])[0])/(2*delta) for j in range(8)])
                gradient_error.append(float(np.max(abs(g-numeric))));assert gradient_error[-1]<1e-8
            part=z['gls_parts'];G=part['G'][0];V=part['V'][0];obs=part['observed'][0]
            e=np.einsum('gki,i->gk',G,x)-obs
            direct=.5*np.einsum('gk,gkl,gl,g->',e,V,e,part['fraction'])
            constant=.5*np.einsum('gk,gkl,gl,g->',obs,V,obs,part['fraction'])
            assert abs(direct-constant-(.5*x@z['gls_H'][0]@x+z['gls_lin'][0]@x))<1e-12
            # Replacing targets must have no effect on any decoder input.
            poison=dict(packet,truth=np.full_like(packet['truth'],1e12))
            z2=design(poison,eps)
            for key in ['a','B','freq','prior_center','prior_P','field_h','gls_H','gls_lin']:
                assert np.array_equal(z[key],z2[key])
            pure=[]
            for tau in [None,.003,.001,0.]:
                choice=dict(loss='nll',eta=0.,frame='residual',tau=tau);w=window(z,0,choice)
                xx,diag=solve(w);ref,refdiag=t.solve_window(w['a'],w['B'],w['f'],tau)
                assert abs(diag['objective']-refdiag['objective'])<=4e-7
                pure.append(dict(tau=tau,objective_difference=abs(diag['objective']-refdiag['objective']),prediction_difference=float(abs(xx-ref).max())))
            probe=[]
            for cid in ['nll_field_e4_t0.003','nll_field_e16_t1','gls_residual_e1_taffine','gls_field_e0_t0.001','nll_residual_e4_t0']:
                xx,diag=solve(window(z,0,BY_ID[cid]));probe.append(dict(candidate=cid,**diag))
            checks.append(dict(scene=sc,eps=eps,gradient_error=max(gradient_error),prior_mineig=z['prior_mineig'],
                               gls_mineig=z['gls_mineig'],pure_trend_equivalence=pure,solver_probes=probe))
    save(OUT/'mechanism_checks.json',dict(status='PASS',checks=checks,reference_target_excluded=True,gls_covariance_scaling_verified=True))
    print('MECHANISM CHECKS PASS',flush=True)


def run_public(chunk,chunks):
    check_sources();assert read(OUT/'mechanism_checks.json')['status']=='PASS'
    for i,case in list(enumerate(d.cases('public')))[chunk::chunks]:
        dest=OUT/'public_results'/f'{d.label(case)}.json'
        if dest.exists():continue
        packet=d.c.s.load_npz(d.source_packet('public',case));z=design(packet,case[3]);rows=[];preds=[];last=None;warm=None
        for choice in CANDIDATES:
            group=(choice['loss'],choice['eta'],choice['frame'])
            if group!=last:warm=None
            pred,warm,diag=fit(z,choice,warm);last=group
            rows.append(dict(choice=choice,metrics=t.metric(pred,packet['truth']),diagnostic=diag));preds.append(pred)
        save(dest,dict(case=case,results=rows))
        np.savez_compressed(dest.with_suffix('.npz'),predictions=np.array(preds))
        print('PUBLIC',i,d.label(case),len(rows),'maxgap',max(v['diagnostic']['maximum_gap'] for v in rows),flush=True)
    save(OUT/f'public_worker_{chunk}.json',dict(complete=True))


def eligible(choice,group):
    if group=='upgrade':return True
    if group=='upgrade_NLL':return choice['loss']=='nll'
    if group=='upgrade_GLS':return choice['loss']=='gls'
    if choice['loss']!='nll':return False
    if group=='no_public_prior':return choice['eta']==0
    if group=='no_trend':return choice['tau']==0
    if group=='residual_penalty':return choice['frame']=='residual'
    if group=='field_penalty':return choice['frame']=='field' or choice['tau']==0
    raise ValueError(group)


def select():
    import pandas as pd
    check_sources();rows=[]
    for case in d.cases('public'):
        result=read(OUT/'public_results'/f'{d.label(case)}.json')
        assert len(result['results'])==len(CANDIDATES)
        for v in result['results']:
            rows.append(dict(scene=case[0],eps=case[3],seed=case[1],block=case[2],candidate=v['choice']['id'],**v['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'public_metrics.csv',index=False)
    scores=df.groupby(['scene','eps','candidate']).agg(rmse=('rmse','mean'),mae=('mae','mean'),n=('rmse','size')).reset_index()
    assert (scores.n==16).all();scores.to_csv(OUT/'public_scores.csv',index=False)
    policies={}
    for (sc,eps),g in scores.groupby(['scene','eps']):
        pp={}
        for name in GROUPS:
            allowed=g[g.candidate.map(lambda cid:eligible(BY_ID[cid],name))]
            win=allowed.sort_values(['rmse','candidate']).iloc[0]
            pp[name]=BY_ID[win.candidate]
        policies.setdefault(sc,{})[str(eps)]=pp
    save(OUT/'chosen.json',dict(public_only=True,policies=policies,public_candidate_fits=len(rows),locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(policies,indent=2),flush=True)


def extra_cases():
    return [[sc,se,b,eps] for sc in SCENES for eps in [2.,4.] for se in [101,211] for b in range(10)]


def prepare_extra():
    from data_and_prior import episode
    check_sources();assert (OUT/'chosen.json').exists()
    contract=read(OUT/'contract.json');ds={};assets={}
    for case in extra_cases():
        sc,se,b,eps=case;dest=OUT/'extra_packets'/f'{d.label(case)}.npz'
        if dest.exists():continue
        if sc not in ds:ds[sc]=d.p.scene_data(sc)
        data=ds[sc]
        if (sc,se) not in assets:assets[sc,se]=d.c.public_assets(sc,se,data)
        net,R,pvar,errors=assets[sc,se];start=contract['extra_starts'][sc][b]
        truth,mu=episode(data,net,start)
        world=dict(N=N,eps=eps,rho=.6,alpha=0.,attack='positive')
        # Identical acquired events across budgets; independent fixed codec coins.
        event_seed=900000+se+23*b;coins=910000+se+41*b+int(eps)*301
        rec=d.p.draw_records(truth,mu,data,world,event_seed)
        packet,_=d.p.GENERALIZED_ENCODE(rec,mu,data,R,world,coins,'comp','residual')
        packet.update(mu=mu,truth=truth,R=R,pvar=pvar,errors=errors,start=np.array(start),lo=data['lo'],hi=data['hi'],
                      counts4=d.c.encode4(rec,mu,R,eps,coins),counts6=d.encode(rec,mu,R,eps,coins,bins=2),
                      event_seed=np.array(event_seed),codec_seed=np.array(coins))
        dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**packet)
    save(OUT/'extra_packet_completion.json',dict(complete=True,cases=120,starts=contract['extra_starts'],selection_already_locked=True))
    print('EXTRA PACKETS READY 120',flush=True)


def legacy_predictions(sc,packet,eps,se):
    oldfile=d.r.OUT/'chosen.json' if eps==2. else d.c.OUT/'chosen.json'
    pol=read(oldfile)['policies'][sc][str(eps)]
    args=[packet[k] for k in ['counts','mu','rad','centers','ng','pvar']]
    pred,_=d.p.fitted_model(sc,*args,eps,list(packet['views']),packet['errors'],d.p.MODEL,alpha=0.,seed=se,steps=160)
    values={'our':pred}
    values['GLS']=d.c.gls(sc,packet,eps,pol['GLS'])[0]
    for name in ['Scalar-D10','Scalar-D4']:
        values[name]=d.c.scalar(packet,eps,pol[name],name)[0]
    d6=read(d.OUT/'chosen.json')['policies'][sc][str(eps)]
    values['Scalar-D6']=d.scalar(packet,packet['counts6'],eps,d6)[0]
    z=t.design(packet,eps);tf=read(t.OUT/'chosen.json')['policies'][sc][str(eps)]
    values[t.METHOD]=t.fit(z,tf)[0]
    return {k:np.clip(v,packet['lo'][:,None,None],packet['hi'][:,None,None]) for k,v in values.items()}


def run_test(phase,chunk,chunks):
    check_sources();chosen=read(OUT/'chosen.json')['policies'];policy_hash=t.sha(OUT/'chosen.json')
    cases=d.cases('test') if phase=='matched' else extra_cases()
    for i,case in list(enumerate(cases))[chunk::chunks]:
        sc,se,b,eps=case;dest=OUT/f'{phase}_results'/f'{d.label(case)}.json'
        if dest.exists():continue
        path=d.source_packet('test',case) if phase=='matched' else OUT/'extra_packets'/f'{d.label(case)}.npz'
        packet=d.c.s.load_npz(path);z=design(packet,eps);pol=chosen[sc][str(eps)];cache={};rows=[];predictions={}
        for method,choice in pol.items():
            if choice['id'] not in cache:cache[choice['id']]=fit(z,choice)
            pred,_,diag=cache[choice['id']];predictions[method]=pred
            rows.append(dict(method=method,choice=choice,metrics=t.metric(pred,packet['truth']),diagnostic=diag))
        if phase=='extra':
            for method,pred in legacy_predictions(sc,packet,eps,se).items():
                predictions[method]=pred;rows.append(dict(method=method,metrics=t.metric(pred,packet['truth'])))
        save(dest,dict(case=case,phase=phase,policy_sha256=policy_hash,packet_sha256=t.sha(path),results=rows))
        np.savez_compressed(dest.with_suffix('.npz'),truth=packet['truth'],**predictions)
        print(phase.upper(),i,d.label(case),'unique upgrades',len(cache),flush=True)
    save(OUT/f'{phase}_worker_{chunk}.json',dict(complete=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','validate','public','select','prepare-extra','matched','extra'])
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='validate':validate()
    elif a.mode=='public':run_public(a.chunk,a.chunks)
    elif a.mode=='select':select()
    elif a.mode=='prepare-extra':prepare_extra()
    else:run_test(a.mode,a.chunk,a.chunks)
