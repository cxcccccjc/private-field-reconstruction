"""Publicly bounded reconstruction with completion of unpenalized directions.

The report channel, public predictor and inherited reconstruction objectives
are unchanged. Only the server-side feasible set and missing prior directions
are repaired. No target field or individual event is accepted by this API.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reviewer_completion_20261015'))
import supplement_runtime as s
from supplement_runtime import np, pd, r, u, q, e, p, m, torch, time, copy
from external import fit_candidate
from scipy.linalg import null_space
from scipy.optimize import minimize, linprog

ROOT=s.ROOT;OLD=s.OUT;OUT=ROOT/'outputs/constraint_repair_20261015'
read=s.read;packet=s.packet;sha=s.sha;stamp=s.stamp;metrics=s.metrics


def save(path,value):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(s.json.dumps(value,indent=2,ensure_ascii=False,default=p.json_default),encoding='utf8')


def envelope(inp,k=4.):
    assert k>0 and np.isfinite(k)
    mu=np.asarray(inp['mu']);R=np.asarray(inp['rad'])[:,:,0,None]
    err=np.asarray(inp['errors']);bias=err.mean(0)
    scale=np.sqrt(np.maximum(np.mean((err-bias[None])**2,axis=0),.03))
    pl=np.asarray(inp['lo'])[:,None,None];ph=np.asarray(inp['hi'])[:,None,None]
    assert np.isfinite(mu).all() and np.isfinite(err).all() and np.all(R>0)
    center=np.clip(mu+bias,pl,ph)
    # Contain the encodable residual interval and a public-error envelope.
    lo=np.maximum(pl,np.minimum(mu-R,mu+bias-k*scale))
    hi=np.minimum(ph,np.maximum(mu+R,mu+bias+k*scale))
    # The public center guarantees a nonempty set, even if mu is unphysical.
    lo=np.minimum(lo,center);hi=np.maximum(hi,center)
    assert np.all(lo<=hi) and np.isfinite(lo).all() and np.isfinite(hi).all()
    return lo,hi,center,scale


def complete_nullspace(w,z,i,strength):
    """Add a prior only in directions unpenalized by both old P and old D."""
    P=(w['P']+w['P'].T)/2
    vals,vec=np.linalg.eigh(P)
    assert vals.min()>-1e-9
    pos=vals>max(1e-14,float(vals.max())*1e-10)
    constraints=[vec[:,pos].T]
    if w['tau']>0:constraints.append(w['D'])
    U=null_space(np.vstack(constraints))
    if not U.shape[1] or strength==0:
        return dict(nullity=int(U.shape[1]),added_trace=0.)
    # z.prior_P = inverse(public normalized covariance) / N.
    cov=np.linalg.inv(z['prior_P'][i]*u.N)
    S=(U.T@cov@U);S=(S+S.T)/2
    add=(strength/u.N)*U@np.linalg.inv(S)@U.T
    new=P+add;rhs=P@w['center']+add@z['prior_center'][i]
    w['P']=(new+new.T)/2
    w['center']=np.linalg.lstsq(w['P'],rhs,rcond=1e-12)[0]
    assert np.max(abs(w['P']@w['center']-rhs))<1e-8
    return dict(nullity=int(U.shape[1]),added_trace=float(np.trace(add)),
        nullspace_prior_minimum=float(np.linalg.eigvalsh(U.T@add@U).min()))


def make_window(z,i,policy,eps,lo,hi,strength,hard):
    cfg=policy['config'];name=policy['partner']
    if name.startswith('previous'):
        w=e.make_window(z,i,cfg,eps);w['D']=r.t.D2
        w['muR']=z['mu'].reshape(-1,8)[i]/z['R'].ravel()[i]
        w['historical_center']=z['prior_center'][i]
    else:w=q.make_window(z,i,cfg,eps)
    assert w['tau'] is not None
    w=copy.deepcopy(w);comp=complete_nullspace(w,z,i,strength)
    if hard:
        mu=z['mu'].reshape(-1,8)[i];R=z['R'].ravel()[i]
        w['lower']=(lo.reshape(-1,8)[i]-mu)/R
        w['upper']=(hi.reshape(-1,8)[i]-mu)/R
    return w,comp


def solve(w):
    """Exact clipped objective; bounded multistart, finite feasible fallback."""
    D=w['D'];h=w['h'];tau=w['tau'];lo=w['lower'];hi=w['upper'];n=len(lo);k=len(D)
    caps=np.maximum(abs(np.maximum(D,0)@hi+np.minimum(D,0)@lo+h),
                    abs(np.maximum(D,0)@lo+np.minimum(D,0)@hi+h))+1e-8
    bounds=list(zip(lo,hi))+[(0.,float(v)) for v in caps]
    E=np.r_[np.c_[-D,np.eye(k)],np.c_[D,np.eye(k)]];offset=np.r_[-h,h]
    def obj(y):
        value,g=e.smooth(w,y[:n]);return u.N*(value+tau*y[n:].sum()),u.N*np.r_[g,np.full(k,tau)]
    center=w['historical_center'];total=w['muR']+center
    starts=[center,np.zeros(n),np.full(n,total.mean())-w['muR']]
    unique=[];candidates=[];errors=[];attempts=[]
    for start in starts:
        x0=np.clip(start,lo,hi)
        if any(np.max(abs(x0-v))<1e-10 for v in unique):continue
        unique.append(x0)
        initial=e.smooth(w,x0)[0]+tau*abs(D@x0+h).sum()
        candidates.append((float(initial),x0.copy(),'public_start',0))
        try:
            sol=minimize(obj,np.r_[x0,abs(D@x0+h)],jac=True,method='SLSQP',bounds=bounds,
                constraints=[dict(type='ineq',fun=lambda y:E@y+offset,jac=lambda y:E)],
                options=dict(ftol=1e-11,maxiter=650))
            xx=sol.x[:n]
            feasible=bool(np.isfinite(xx).all() and np.all(xx>=lo-1e-7) and np.all(xx<=hi+1e-7))
            if feasible:
                xx=np.clip(xx,lo,hi);val=e.smooth(w,xx)[0]+tau*abs(D@xx+h).sum()
                if np.isfinite(val):candidates.append((float(val),xx.copy(),'optimized',int(sol.nit)))
            attempts.append(dict(success=bool(sol.success),feasible=feasible,iterations=int(sol.nit),message=str(sol.message)))
        except (ValueError,FloatingPointError,RuntimeError) as exc:errors.append(str(exc))
    candidates.sort(key=lambda a:a[0]);val,x,origin,nit=candidates[0]
    assert np.isfinite(x).all() and np.all(x>=lo) and np.all(x<=hi)
    _,grad=e.smooth(w,x);y=np.r_[x,abs(D@x+h)];g=np.r_[grad,np.full(k,tau)]
    lp=linprog(g,A_ub=-E,b_ub=offset,bounds=bounds,method='highs')
    gap=max(0.,float(g@y-lp.fun)) if lp.success else None
    return x,dict(objective=val,origin=origin,iterations=nit,stationarity_gap=gap,
        optimizer_attempts=attempts,optimizer_errors=errors,finite_and_feasible=True,
        no_global_optimum_claim=True)


def fit(inp,scene,eps,policy,strength=.25,k=4.,hard=True,base=None):
    inp={name:inp[name] for name in u.ALLOWLIST}
    lo,hi,center,scale=envelope(inp,k);name=policy['partner'];cfg=policy['config'];beg=time.perf_counter()
    # Inherited bounded affine/trend routines keep their original solution.
    if name in ['GLS','Scalar-D10',r.t.METHOD] or cfg.get('tau') is None:
        extra=dict(inp,pvar=np.maximum(.03,np.mean(inp['errors']**2,axis=(0,3))))
        try:
            pred,diag=fit_candidate(scene,extra,eps,name,cfg)
            if not np.isfinite(pred).all():raise FloatingPointError('Nonfinite inherited prediction')
        except (ValueError,FloatingPointError,RuntimeError) as exc:
            pred=center.copy();diag=dict(fallback='public_center',error=str(exc))
        raw=pred.copy();pred=np.clip(pred,lo,hi) if hard else pred
        return pred,dict(seconds=time.perf_counter()-beg,retained_solver=True,
            projection_nodes=int(np.sum(abs(pred-raw)>1e-10)),inherited=diag)
    xs=[];diags=[]
    with r.population(int(np.sum(inp['ng']))):
        z=u.design(inp,eps)
        for i in range(len(z['a'])):
            w,comp=make_window(z,i,policy,eps,lo,hi,strength,hard);xx,diag=solve(w)
            diags.append(dict(diag,completion=comp));xs.append(xx)
        pred=z['mu']+z['R'][...,None]*np.asarray(xs).reshape(z['shape'])
    pred=np.clip(pred,lo,hi) if hard else np.clip(pred,inp['lo'][:,None,None],inp['hi'][:,None,None])
    assert np.isfinite(pred).all()
    if hard:assert np.all(pred>=lo) and np.all(pred<=hi)
    return pred,dict(seconds=time.perf_counter()-beg,windows=diags,hard=hard,strength=strength,k=k)


def guarded_base(base,inp,k=4.):
    lo,hi,_,_=envelope(inp,k);return np.clip(base,lo,hi)


def mix(base,aux,weight,inp,k=4.):
    assert 0<=weight<=1
    lo,hi,_,_=envelope(inp,k)
    out=np.clip((1-weight)*guarded_base(base,inp,k)+weight*aux,lo,hi)
    assert np.isfinite(out).all() and np.all(out>=lo) and np.all(out<=hi)
    return out
