"""Round 2: exact clipped D10 response without an artificial residual box.

All public policies are inherited from round 1, before round-2 target evaluation.
This nonlinear problem is not claimed convex or globally optimized.
"""
from pathlib import Path
import argparse,importlib.util,sys,time
sp=importlib.util.spec_from_file_location('convex_upgrade',Path(__file__).with_name('run_upgrade.py'))
u=importlib.util.module_from_spec(sp);sys.modules[sp.name]=u;sp.loader.exec_module(u)
np,t,d,m=u.np,u.t,u.d,u.m
from scipy.optimize import minimize,linprog
OUT=u.OUT/'exact_extension'
LEFT=m.INTEGRATION_CUTS[:-1];RIGHT=m.INTEGRATION_CUTS[1:]
MID=(LEFT+RIGHT)/2
INDEX=np.minimum(6,np.floor(MID*7).astype(int))
GX,GW=np.polynomial.legendre.leggauss(3)
MASK=np.stack([np.eye(4)[np.minimum(3,np.searchsorted(m.CUTS[v],MID,side='right')-1)].T for v in [0,1]])
GROUPS=['upgrade_NLL','upgrade_GLS','no_public_prior','no_trend','residual_penalty','field_penalty']


def save(path,value):u.save(path,value)


def register():
    u.check_sources();policy=u.read(u.OUT/'chosen.json')
    c=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        reason='Matched CO2 box-constrained oracle error 0.183673 exceeds retained GLS 0.170481 at epsilon=4. The first-round residual box, not the sensor mechanism, imposes this floor.',
        change='Remove artificial x in [-1,1]; retain only original physical field bounds. Evaluate exactly the clipped D10 expectation and its Jacobian by split-root degree-four integration.',
        unchanged='All public parameters, prior means/covariances, loss type, trend frame/strength, reports and public neural context inherited without retuning.',
        policies=policy['policies'],policy_sha256=t.sha(u.OUT/'chosen.json'),groups=GROUPS,
        initialization='Three deterministic report/public starts: round-1 box solution, public center x=0, public mean error clipped to physical limits. Select by objective only.',
        solver='Analytic-gradient epigraph SLSQP and scaled refinement; no convexity or global-optimality claim. First-order linear-oracle gap is a stationarity diagnostic only.',
        scope='Second exploratory correction designed after matched round-1 results. Additional target-block metrics were not inspected for this design. Same fixed extra targets; not an independent third test set.',
        source_hashes={str(Path(__file__).relative_to(u.ROOT)):t.sha(__file__),str(Path(u.__file__).relative_to(u.ROOT)):t.sha(u.__file__)})
    save(OUT/'contract.json',c);print('EXACT EXTENSION REGISTERED; no public retuning',flush=True)


def check():
    c=u.read(OUT/'contract.json')
    assert all(t.sha(u.ROOT/k)==v for k,v in c['source_hashes'].items())
    assert c['policy_sha256']==t.sha(u.OUT/'chosen.json')


def exact_law(x,a,weights,eps):
    # Each public segment lies inside one linear interpolation interval.
    slope=7*(x[INDEX+1]-x[INDEX]);intercept=x[INDEX]-slope*(INDEX/7)
    safe=np.where(abs(slope)>1e-12,slope,1.)
    roots=[np.where(abs(slope)>1e-12,np.clip((s-intercept)/safe,LEFT,RIGHT),LEFT) for s in [-1.,1.]]
    knots=np.sort(np.stack([LEFT,roots[0],roots[1],RIGHT],axis=-1),axis=-1)
    aa,bb=knots[:,:-1],knots[:,1:]
    nodes=aa[...,None]+(bb-aa)[...,None]*(GX+1)/2
    qw=(bb-aa)[...,None]*GW/2
    beta=np.stack([4*(1-nodes)**3,12*nodes*(1-nodes)**2,12*nodes**2*(1-nodes),4*nodes**3],axis=-1)
    den=np.einsum('psqi,gi->gpsq',beta,weights)
    raw=slope[:,None,None]*nodes+intercept[:,None,None]
    response=np.clip(raw,-1,1)
    value_piece=(den*qw[None]*response[None]).sum((-1,-2))
    values=np.einsum('gkp,gp->gk',MASK,value_piece)
    fraction=7*nodes-INDEX[:,None,None]
    interior=(raw>-1)&(raw<1)
    weighted=den*qw[None]*interior[None]
    wl=(weighted*(1-fraction)[None]).sum((-1,-2));wr=(weighted*fraction[None]).sum((-1,-2))
    grad_piece=np.zeros((2,len(LEFT),8))
    grad_piece[:,np.arange(len(LEFT)),INDEX]=wl
    grad_piece[:,np.arange(len(LEFT)),INDEX+1]=wr
    grad_values=np.einsum('gkp,gpi->gki',MASK,grad_piece)
    lam=(np.exp(eps)-1)/(np.exp(eps)+9)
    p=a.reshape(2,10).copy();J=np.zeros((2,10,8))
    p[:,:8:2]+=lam*values/2;p[:,1:8:2]-=lam*values/2
    J[:,:8:2]=lam*grad_values/2;J[:,1:8:2]=-lam*grad_values/2
    return p.reshape(20),J.reshape(20,8)


def make_window(z,i,choice,eps):
    w=u.window(z,i,choice)
    shape=z['shape'];c=i//shape[1];mu=z['mu'].reshape(-1,8)[i];R=z['R'].ravel()[i]
    w.update(weights=z['clock'].reshape(-1,2,5)[i,:,1:],eps=eps,
             V=z['gls_parts']['V'][i],observed=z['gls_parts']['observed'][i],fraction=z['gls_parts']['fraction'],
             lower=(z['lo'][c]-mu)/R,upper=(z['hi'][c]-mu)/R)
    return w


def smooth(w,x):
    p,J=exact_law(x,w['a'],w['weights'],w['eps'])
    if w['loss']=='nll':
        val=-float(w['f']@np.log(p/w['a']));g=-(J.T@(w['f']/p))
    else:
        P=p.reshape(2,10);JJ=J.reshape(2,10,8)
        diff=P[:,:8:2]-P[:,1:8:2]-w['observed']
        jac=JJ[:,:8:2]-JJ[:,1:8:2]
        val=.5*float(np.einsum('gk,gkl,gl,g->',diff,w['V'],diff,w['fraction']))
        # Subtract an x-independent term so comparisons match round 1.
        val-=.5*float(np.einsum('gk,gkl,gl,g->',w['observed'],w['V'],w['observed'],w['fraction']))
        g=np.einsum('gki,gkl,gl,g->i',jac,w['V'],diff,w['fraction'])
    r=x-w['center'];pr=w['P']@r
    return val+.5*float(r@pr),g+pr


def solve(w,initial):
    tau=w['tau'];assert tau is not None
    h=w['h'];lower=w['lower'];upper=w['upper'];xb=list(zip(lower,upper))
    pos=np.maximum(t.D2,0);neg=np.minimum(t.D2,0)
    cap=np.maximum(abs(pos@upper+neg@lower+h),abs(pos@lower+neg@upper+h))+1e-8
    bounds=xb+[(0.,v) for v in cap];offset=np.r_[-h,h]
    def obj(y):
        val,g=smooth(w,y[:8]);return val+tau*y[8:].sum(),np.r_[g,np.full(6,tau)]
    constraints=[dict(type='ineq',fun=lambda y:t.EPIGRAPH@y+offset,jac=lambda y:t.EPIGRAPH)]
    starts=[initial,np.zeros(8),w['center']];candidates=[]
    for x0 in starts:
        x0=np.clip(x0,lower,upper)
        if tau==0:
            sol=minimize(lambda v:smooth(w,v),x0,jac=True,bounds=xb,method='L-BFGS-B',
                         options=dict(ftol=1e-14,gtol=1e-9,maxiter=1000,maxls=40))
            x=sol.x
        else:
            sol=minimize(obj,np.r_[x0,abs(t.D2@x0+h)],jac=True,bounds=bounds,method='SLSQP',constraints=constraints,
                         options=dict(ftol=1e-12,maxiter=600))
            x=sol.x[:8]
        value=smooth(w,x)[0]+tau*abs(t.D2@x+h).sum()
        candidates.append((float(value),x.copy(),bool(sol.success),int(sol.nit)))
    # Always retain the feasible round-1 start; the corrected solver cannot
    # silently increase its own objective relative to that start.
    initial=np.clip(initial,lower,upper)
    initial_obj=smooth(w,initial)[0]+tau*abs(t.D2@initial+h).sum()
    candidates.append((float(initial_obj),initial.copy(),True,0))
    candidates.sort(key=lambda v:v[0]);value,x,success,nit=candidates[0]
    _,g=smooth(w,x);y=np.r_[x,abs(t.D2@x+h)];grad=np.r_[g,np.full(6,tau)]
    oracle=linprog(grad,A_ub=-t.EPIGRAPH,b_ub=np.r_[-h,h],bounds=bounds,method='highs')
    assert oracle.success
    stationarity=max(0.,float(grad@y-oracle.fun))
    # A scaled second pass resolves poorly conditioned endpoint solutions.
    if stationarity>2e-5:
        def scaled(y):
            v,g=obj(y);return 2048*v,2048*g
        sol=minimize(scaled,y,jac=True,bounds=bounds,method='SLSQP',constraints=constraints,
                     options=dict(ftol=1e-11,maxiter=1000))
        xx=sol.x[:8];vv=smooth(w,xx)[0]+tau*abs(t.D2@xx+h).sum()
        if vv<=value+1e-10:
            x=xx;value=float(vv);success=bool(sol.success);nit+=int(sol.nit)
            _,g=smooth(w,x);y=np.r_[x,abs(t.D2@x+h)];grad=np.r_[g,np.full(6,tau)]
            oracle=linprog(grad,A_ub=-t.EPIGRAPH,b_ub=np.r_[-h,h],bounds=bounds,method='highs')
            assert oracle.success;stationarity=max(0.,float(grad@y-oracle.fun))
    assert np.isfinite(x).all() and (x>=lower-1e-7).all() and (x<=upper+1e-7).all()
    assert value<=initial_obj+1e-8
    return x,dict(objective=value,initial_objective=float(initial_obj),stationarity_gap=stationarity,
                  success=success,iterations=nit,outside_encoding_range_fraction=float(np.mean(abs(x)>1+1e-8)),
                  multistart_objectives=[v[0] for v in candidates],global_optimum_claimed=False)


def fit(z,choice,eps):
    _,initial,_=u.fit(z,choice);states=[];diags=[];began=time.perf_counter()
    for i in range(len(z['a'])):
        x,diag=solve(make_window(z,i,choice,eps),initial[i]);states.append(x);diags.append(diag)
    states=np.array(states);pred=z['mu']+z['R'][...,None]*states.reshape(z['shape'])
    pred=np.clip(pred,z['lo'][:,None,None],z['hi'][:,None,None])
    return pred,dict(seconds=time.perf_counter()-began,windows=diags,
                     max_stationarity_gap=max(v['stationarity_gap'] for v in diags),
                     all_objectives_no_worse_than_box=True)


def validate():
    check();rng=np.random.default_rng(1120261014);checks=[]
    for sc in u.SCENES:
        for eps in [2.,4.]:
            packet=d.c.s.load_npz(d.source_packet('public',[sc,211,0,eps]));z=u.design(packet,eps)
            for scale in [.8,2.,5.]:
                xx=rng.uniform(-scale,scale,size=z['shape']);ps=[];js=[]
                for i,x in enumerate(xx.reshape(-1,8)):
                    p,J=exact_law(x,z['a'][i],z['clock'].reshape(-1,2,5)[i,:,1:],eps);ps.append(p);js.append(J)
                field=(z['mu']+z['R'][...,None]*xx)@m.IP.T
                torch=t.torch
                ref=m.law(torch.tensor(field),torch.tensor(z['mu']@m.IP.T),torch.tensor(packet['rad']),
                          torch.tensor(packet['centers']),torch.tensor(z['clock'][...,1:]),eps,[0,1]).numpy()
                error=float(abs(np.array(ps).reshape(ref.shape)-ref).max());assert error<1e-12
                x=xx.reshape(-1,8)[0];delta=1e-6
                numeric=np.stack([(exact_law(x+delta*np.eye(8)[j],z['a'][0],z['clock'][0,0,:,1:],eps)[0]-
                                   exact_law(x-delta*np.eye(8)[j],z['a'][0],z['clock'][0,0,:,1:],eps)[0])/(2*delta) for j in range(8)],axis=-1)
                graderr=float(abs(js[0]-numeric).max());assert graderr<1e-8
                for loss in ['nll','gls']:
                    choice=dict(loss=loss,eta=1.,frame='field',tau=.003);w=make_window(z,0,choice,eps)
                    _,g=smooth(w,x);numeric=np.array([(smooth(w,x+delta*np.eye(8)[j])[0]-smooth(w,x-delta*np.eye(8)[j])[0])/(2*delta) for j in range(8)])
                    assert abs(g-numeric).max()<1e-7
                checks.append(dict(scene=sc,eps=eps,range=scale,exact_probability_error=error,jacobian_error=graderr))
    save(OUT/'mechanism_checks.json',dict(status='PASS',checks=checks,law_verified_both_inside_and_outside_range=True,
                                         convexity_claimed=False,public_policies_unchanged=True))
    print('EXACT LAW AND JACOBIAN CHECKS PASS',flush=True)


def run(phase,chunk,chunks):
    check();assert u.read(OUT/'mechanism_checks.json')['status']=='PASS'
    cases=d.cases('test') if phase=='matched' else u.extra_cases();policies=u.read(OUT/'contract.json')['policies']
    for i,case in list(enumerate(cases))[chunk::chunks]:
        sc,se,b,eps=case;dest=OUT/f'{phase}_results'/f'{d.label(case)}.json'
        if dest.exists():continue
        source=d.source_packet('test',case) if phase=='matched' else u.OUT/'extra_packets'/f'{d.label(case)}.npz'
        packet=d.c.s.load_npz(source);z=u.design(packet,eps);cache={};rows=[];preds={}
        for method in GROUPS:
            choice=policies[sc][str(eps)][method]
            if choice['id'] not in cache:cache[choice['id']]=fit(z,choice,eps)
            pred,diag=cache[choice['id']];name='exact_'+method;preds[name]=pred
            rows.append(dict(method=name,choice=choice,metrics=t.metric(pred,packet['truth']),diagnostic=diag))
        # The round-1 loss selection itself is also frozen, not selected on tests.
        overall=policies[sc][str(eps)]['upgrade'];pred,diag=cache[overall['id']]
        preds['exact_upgrade']=pred;rows.append(dict(method='exact_upgrade',choice=overall,metrics=t.metric(pred,packet['truth']),diagnostic=diag))
        save(dest,dict(case=case,phase=phase,results=rows,source_sha256=t.sha(source),policy_sha256=t.sha(u.OUT/'chosen.json')))
        np.savez_compressed(dest.with_suffix('.npz'),truth=packet['truth'],**preds)
        print('EXACT',phase,i,d.label(case),'unique fits',len(cache),flush=True)
    save(OUT/f'{phase}_worker_{chunk}.json',dict(complete=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','validate','matched','extra'])
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='validate':validate()
    else:run(a.mode,a.chunk,a.chunks)
