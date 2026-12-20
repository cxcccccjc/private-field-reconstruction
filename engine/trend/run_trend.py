"""L1 trend filtering with the frozen D10 multinomial observation model.

The only newly fitted method is trend filtering. Public selection precedes test.
No private reference target enters design() or solve_window().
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
spec = importlib.util.spec_from_file_location('d6_frozen_inputs', ROOT/'work/residual_d6_20261014/run_d6.py')
d = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = d
spec.loader.exec_module(d)
np, m, torch = d.np, d.c.m, d.c.torch
from scipy.optimize import minimize, linprog

OUT = ROOT/'outputs/residual_trend_filter_20261014'
METHOD = 'L1-Trend-D10'
D2 = np.diff(np.eye(8), n=2, axis=0)
EPIGRAPH = np.r_[np.c_[-D2, np.eye(6)], np.c_[D2, np.eye(6)]]
BOUNDS = [(-1., 1.)]*8 + [(0., 4.)]*6
# Fixed before any public or test evaluation. Ordered from smoother to flexible.
CANDIDATES = [dict(id='affine', tau=None)] + [dict(id=f'tau_{v:g}', tau=v) for v in
              [1., .3, .1, .03, .01, .003, .001, .0003, .0001, .00003, .00001, 0.]]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=d.p.json_default), encoding='utf-8')


def register():
    originals = [d.source_packet(phase, case) for phase in ['public', 'test'] for case in d.cases(phase)]
    originals += list((d.OUT/'analysis').glob('*.csv'))
    originals += list((d.OUT/'analysis').glob('predictions_*.npz'))
    contract = dict(method=METHOD, paper_name='l1 Trend Filtering',
        citation='S.-J. Kim, K. Koh, S. Boyd, D. Gorinevsky. l1 Trend Filtering. SIAM Review 51(2):339-360, 2009.',
        paper_url='https://web.stanford.edu/~boyd/papers/l1_trend_filter.html',
        adaptation='Retain second-difference L1 regularization; replace original squared observed-value loss with exact D10 category NLL. Not the unmodified author system.',
        objective='For each site/window, minimize -sum_j (n_j/N)*log(p_j(x)) + tau*||D2*x||_1, x in [-1,1]^8; F=mu+R*x. Affine candidate is tau->infinity. N=sum cohort sizes.',
        likelihood='Freeze the same 75-update report-only clock estimate; affine category law integrates linear residual against cubic clock density exactly within residual bounds.',
        bounds='Eight normalized residual nodes in [-1,1]; final forecast clipped to the same physical bounds as retained methods. No added quadratic shrinkage or learned residual basis.',
        solver='Analytic-gradient SLSQP epigraph, ftol=1e-12, maxiter=1000; L-BFGS-B for unpenalized and affine limits. Convex first-order lower-bound certificate using an independent HiGHS linear oracle; gap<=2e-7 for every accepted solution.',
        candidates=CANDIDATES, public_cases=d.cases('public'), test_cases=d.cases('test'),
        public_candidate_fits=96*len(CANDIDATES), test_fits=240,
        selection='Mean public NRMSE over 8 preceding blocks x 2 repetitions, per scene/epsilon; candidate-id tie break. Freeze choices before testing.',
        condition=dict(N=2048,rho=.6,alpha=0.,epsilons=[2.,4.],G=2,D=10,query_nodes=8),
        unchanged='Original events, counts, public models/centers/radii/normalization, test targets, splits, our and all retained competitor predictions.',
        source_hashes={str(Path(__file__).relative_to(ROOT)):sha(__file__), str(Path(m.__file__).relative_to(ROOT)):sha(m.__file__)},
        original_artifact_hashes={str(p.relative_to(ROOT)):sha(p) for p in originals})
    dest=OUT/'contract.json'
    if dest.exists():
        assert read(dest)==contract
    else:
        save(dest,contract)
    print('REGISTERED',contract['public_candidate_fits'],'public fits;',240,'test fits',flush=True)


def check_sources():
    c=read(OUT/'contract.json')
    assert all(sha(ROOT/p)==v for p,v in c['source_hashes'].items())


def design(packet, eps):
    # Deliberate inference allowlist: reference fields and raw events excluded.
    counts, mu, radii = packet['counts'], packet['mu'], packet['rad']
    views=list(packet['views'])
    assert counts.shape[-2:]==(2,10) and np.all(counts.sum(-1)==packet['ng'])
    assert np.max(abs(radii[:,:,0]-radii[:,:,1]))<1e-12
    assert np.max(abs(packet['centers']-(mu@m.IP.T)[:,:,None,:]))<1e-12
    clock=m.clock_estimate(counts,eps,views)
    den=np.einsum('ctgi,qi->ctgq',clock[...,1:],m.PBI)
    q=1/(np.exp(eps)+9); lam=1-10*q
    shape=counts.shape
    a=np.zeros(shape); B=np.zeros((*shape,8))
    for g,v in enumerate(views):
        bins=np.minimum(3,np.searchsorted(m.CUTS[int(v)],m.QU,side='right')-1)
        for k in range(4):
            massweights=den[:,:,g]*m.QW*(bins==k)
            mass=massweights.sum(-1)
            response=massweights@m.IP
            a[:,:,g,2*k]=q+lam*mass/2
            a[:,:,g,2*k+1]=a[:,:,g,2*k]
            B[:,:,g,2*k]=lam*response/2
            B[:,:,g,2*k+1]=-B[:,:,g,2*k]
        a[:,:,g,8:]=q+lam*clock[:,:,g,0,None]/2
    assert np.max(abs(a.sum(-1)-1))<1e-12
    assert np.max(abs(B.sum(-2)))<1e-12
    return dict(a=a.reshape(-1,20), B=B.reshape(-1,20,8),
                freq=counts.reshape(-1,20)/packet['ng'].sum(), clock=clock,
                mu=mu,R=radii[:,:,0],shape=mu.shape,lo=packet['lo'],hi=packet['hi'])


def loss_grad(a,B,f,x):
    prob=a+B@x
    assert prob.min()>0
    # Removing the x-independent base log probability improves stopping accuracy.
    return -float(f@np.log(prob/a)), -(B.T@(f/prob))


def certificate(a,B,f,x,tau):
    _,g=loss_grad(a,B,f,x)
    if tau is None:
        H=np.c_[1-m.GRID,m.GRID]
        gg=H.T@g
        lower=-abs(gg).sum()
        return max(0.,float(g@x-lower)),None
    y=np.r_[x,abs(D2@x)]
    grad=np.r_[g,np.full(6,tau)]
    opt=linprog(grad,A_ub=-EPIGRAPH,b_ub=np.zeros(12),bounds=BOUNDS,method='highs',
                options=dict(dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9))
    assert opt.success,opt.message
    return max(0.,float(grad@y-opt.fun)),opt.x


def solve_window(a,B,f,tau,initial=None):
    x0=np.zeros(8) if initial is None else np.clip(initial,-1,1)
    if tau is None:
        H=np.c_[1-m.GRID,m.GRID]
        def obj(v):
            fun,grad=loss_grad(a,B,f,H@v)
            return fun,H.T@grad
        sol=minimize(obj,np.array([x0[0],x0[-1]]),jac=True,bounds=[(-1,1)]*2,
                     method='L-BFGS-B',options=dict(ftol=1e-15,gtol=1e-11,maxiter=1000,maxls=40))
        x=H@sol.x
    elif tau==0:
        sol=minimize(lambda x:loss_grad(a,B,f,x),x0,jac=True,bounds=BOUNDS[:8],method='L-BFGS-B',
                     options=dict(ftol=1e-15,gtol=1e-11,maxiter=1000,maxls=40))
        x=sol.x
    else:
        def obj(y):
            fun,grad=loss_grad(a,B,f,y[:8])
            return fun+tau*y[8:].sum(),np.r_[grad,np.full(6,tau)]
        y0=np.r_[x0,abs(D2@x0)]
        sol=minimize(obj,y0,jac=True,bounds=BOUNDS,method='SLSQP',
                     constraints=[dict(type='ineq',fun=lambda y:EPIGRAPH@y,jac=lambda y:EPIGRAPH)],
                     options=dict(ftol=1e-12,maxiter=1000))
        x=sol.x[:8]
    assert np.max(abs(x))<=1+1e-8
    gap,_=certificate(a,B,f,x,tau)
    # A convex lower bound is a stronger acceptance criterion than a solver flag.
    if gap>2e-7 and tau is not None:
        for numerical_scale in [2048.,128.,8192.,1.]:
            def obj2(y):
                fun,grad=loss_grad(a,B,f,y[:8])
                # Rescaling changes numerical tolerances, not the minimizer.
                return numerical_scale*(fun+(tau or 0)*y[8:].sum()),numerical_scale*np.r_[grad,np.full(6,tau or 0)]
            refined=minimize(obj2,np.r_[x,abs(D2@x)],jac=True,bounds=BOUNDS,method='SLSQP',
                             constraints=[dict(type='ineq',fun=lambda y:EPIGRAPH@y,jac=lambda y:EPIGRAPH)],
                             options=dict(ftol=1e-14,maxiter=2000))
            x=refined.x[:8];sol=refined;gap,_=certificate(a,B,f,x,tau)
            if gap<=2e-7:break
    assert gap<=2e-7,(tau,gap,sol.message)
    objective=loss_grad(a,B,f,x)[0]+(tau*np.abs(D2@x).sum() if tau is not None else 0.)
    return x,dict(gap=gap,objective=objective,iterations=int(sol.nit),solver_success=bool(sol.success),
                  curvature=float(abs(D2@x).sum()),bound_fraction=float(np.mean(abs(x)>1-1e-6)))


def fit(z,choice,initial=None):
    start=time.perf_counter();xs=[];diags=[]
    for i,(a,B,f) in enumerate(zip(z['a'],z['B'],z['freq'])):
        x,diag=solve_window(a,B,f,choice['tau'],None if initial is None else initial[i])
        xs.append(x);diags.append(diag)
    xs=np.array(xs)
    pred=z['mu']+z['R'][...,None]*xs.reshape(z['shape'])
    pred=np.clip(pred,z['lo'][:,None,None],z['hi'][:,None,None])
    return pred,xs,dict(seconds=time.perf_counter()-start,maximum_gap=max(x['gap'] for x in diags),
                       mean_iterations=float(np.mean([x['iterations'] for x in diags])),
                       all_solver_success=all(x['solver_success'] for x in diags),windows=diags)


def metric(pred,truth):
    err=pred-truth
    return dict(rmse=float(np.sqrt((err*err).mean())),mae=float(abs(err).mean()))


def validate():
    check_sources();checks=[];rng=np.random.default_rng(120143)
    for scene in d.SCENES:
        for eps in [2.,4.]:
            packet=d.c.s.load_npz(d.source_packet('public',[scene,211,0,eps]));z=design(packet,eps)
            for special in ['random','boundary']:
                x=rng.uniform(-1,1,size=z['shape']) if special=='random' else rng.choice([-1.,1.],size=z['shape'])
                field=(packet['mu']+z['R'][...,None]*x)@m.IP.T
                ref=m.law(torch.tensor(field),torch.tensor(packet['mu']@m.IP.T),torch.tensor(packet['rad']),
                          torch.tensor(packet['centers']),torch.tensor(z['clock'][...,1:]),eps,list(packet['views'])).numpy()
                affine=(z['a']+np.einsum('nij,nj->ni',z['B'],x.reshape(-1,8))).reshape(ref.shape)
                error=float(np.max(abs(ref-affine)));assert error<1e-12
                checks.append(dict(scene=scene,eps=eps,kind=special,exact_law_error=error))
            a,B,f=z['a'][0],z['B'][0],z['freq'][0]
            x=rng.uniform(-.8,.8,8);_,analytic=loss_grad(a,B,f,x);delta=1e-6
            numeric=np.array([(loss_grad(a,B,f,x+delta*np.eye(8)[j])[0]-loss_grad(a,B,f,x-delta*np.eye(8)[j])[0])/(2*delta) for j in range(8)])
            assert np.max(abs(numeric-analytic))<1e-8
            # Independent derivative-bisection solution for a constant residual.
            low,high=-1.,1.
            for _ in range(90):
                mid=(low+high)/2
                if loss_grad(a,B,f,np.full(8,mid))[1].sum()>0:high=mid
                else:low=mid
            constant=np.full(8,(low+high)/2)
            chain=[];warm=None
            for choice in CANDIDATES:
                xx,diag=solve_window(a,B,f,choice['tau'],warm);warm=xx
                assert diag['objective']<=loss_grad(a,B,f,constant)[0]+2e-7
                chain.append(dict(choice=choice,**diag))
            checks.append(dict(scene=scene,eps=eps,gradient_error=float(np.max(abs(numeric-analytic))),solvers=chain))
    save(OUT/'mechanism_checks.json',dict(status='PASS',checks=checks,
         proof='Within x in [-1,1], convex interpolation never clips; category probabilities are positive affine functions. Hessian sum_j f_j B_j B_j^T/p_j^2 is PSD. L1 penalty and box are convex. Certificate gap bounds global suboptimality.'))
    print('VALIDATION PASS: exact observation law, gradients, global convex gaps',flush=True)


def public(chunk,chunks):
    check_sources();assert read(OUT/'mechanism_checks.json')['status']=='PASS'
    for index,case in list(enumerate(d.cases('public')))[chunk::chunks]:
        key=d.label(case);dest=OUT/'public_results'/f'{key}.json'
        if dest.exists():continue
        packet=d.c.s.load_npz(d.source_packet('public',case));z=design(packet,case[3]);warm=None;results=[];preds=[];states=[]
        for choice in CANDIDATES:
            pred,warm,diag=fit(z,choice,warm)
            results.append(dict(choice=choice,metrics=metric(pred,packet['truth']),diagnostic=diag));preds.append(pred);states.append(warm)
        save(dest,dict(case=case,index=index,results=results))
        np.savez_compressed(dest.with_suffix('.npz'),predictions=np.array(preds),normalized_residuals=np.array(states))
        print('PUBLIC',index,key,'maxgap',max(v['diagnostic']['maximum_gap'] for v in results),flush=True)
    save(OUT/f'public_worker_{chunk}.json',dict(complete=True))


def select():
    import pandas as pd
    check_sources();rows=[]
    for case in d.cases('public'):
        result=read(OUT/'public_results'/f'{d.label(case)}.json')
        assert result['case']==case and len(result['results'])==len(CANDIDATES)
        for v in result['results']:
            rows.append(dict(scene=case[0],seed=case[1],block=case[2],eps=case[3],candidate=v['choice']['id'],**v['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'public_metrics.csv',index=False)
    scores=df.groupby(['scene','eps','candidate']).agg(rmse=('rmse','mean'),mae=('mae','mean'),n=('rmse','size')).reset_index()
    assert (scores.n==16).all();scores.to_csv(OUT/'public_scores.csv',index=False);policies={}
    for (sc,eps),group in scores.groupby(['scene','eps']):
        winner=group.sort_values(['rmse','candidate']).iloc[0]
        choice=next(v for v in CANDIDATES if v['id']==winner.candidate)
        policies.setdefault(sc,{})[str(eps)]=choice
    save(OUT/'chosen.json',dict(public_only=True,policies=policies,public_candidate_fits=len(rows)))
    print('SELECTED',json.dumps(policies),flush=True)


def test(chunk,chunks):
    check_sources();choicefile=OUT/'chosen.json';policies=read(choicefile)['policies'];policy_hash=sha(choicefile)
    for index,case in list(enumerate(d.cases('test')))[chunk::chunks]:
        key=d.label(case);dest=OUT/'test_results'/f'{key}.json'
        if dest.exists():continue
        packet=d.c.s.load_npz(d.source_packet('test',case));z=design(packet,case[3]);choice=policies[case[0]][str(case[3])]
        pred,x,diag=fit(z,choice)
        save(dest,dict(case=case,choice=choice,method=METHOD,policy_sha256=policy_hash,metrics=metric(pred,packet['truth']),diagnostic=diag))
        np.savez_compressed(dest.with_suffix('.npz'),prediction=pred,normalized_residual=x)
        print('TEST',index,key,'maxgap',diag['maximum_gap'],flush=True)
    save(OUT/f'test_worker_{chunk}.json',dict(complete=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','validate','public','select','test']);ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);args=ap.parse_args()
    if args.mode=='register':register()
    elif args.mode=='validate':validate()
    elif args.mode=='public':public(args.chunk,args.chunks)
    elif args.mode=='select':select()
    elif args.mode=='test':test(args.chunk,args.chunks)
