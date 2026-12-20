"""Isolated execution helpers; retain the legacy common module's identity."""
from pathlib import Path
import os, sys, json, importlib.util, time, hashlib, contextlib, copy
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/reviewer_completion_20261015'
sp=importlib.util.spec_from_file_location('review_completion_pair',ROOT/'work/pair_primary_round1/run.py')
r=importlib.util.module_from_spec(sp);sys.modules[sp.name]=r;sp.loader.exec_module(r)
np,p,c,d,u,q,e=r.np,r.d.p,r.d.c,r.d,r.u,r.q,r.e
torch=p.torch;torch.set_num_threads(1)
import pandas as pd
from scipy.optimize import minimize
m=c.m;o=c.o
dp=sys.modules['data_and_prior']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def packet(path):return r.packet(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,obj):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=p.json_default),encoding='utf8')
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def metrics(pred,truth,std=None):
    err=pred-truth
    z=dict(rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),mse=float(np.mean(err**2)),
        p95=float(np.quantile(abs(err),.95)),maximum=float(abs(err).max()),
        shape_rmse=float(np.sqrt(np.mean((err-err.mean(-1,keepdims=True))**2))),
        increment_rmse=float(np.sqrt(np.mean(np.diff(err,axis=-1)**2))))
    if std is not None:z['physical_rmse']=float(np.sqrt(np.mean((err*std[:,None,None])**2)))
    return z

@contextlib.contextmanager
def physical_bounds(scene,lo,hi):
    before=p.MODEL[scene]
    p.MODEL[scene]=dict(before,physical_lo=np.asarray(lo).tolist(),physical_hi=np.asarray(hi).tolist())
    try:yield
    finally:p.MODEL[scene]=before

def base_fit(scene,pk,eps,fit_seed):
    with physical_bounds(scene,pk['lo'],pk['hi']):
        pred,diag=p.fitted_model(scene,*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],
            eps,list(pk['views']),pk['errors'],p.MODEL,alpha=0.,seed=fit_seed,steps=160)
    return np.clip(pred,pk['lo'][:,None,None],pk['hi'][:,None,None]),diag

def gls_refined(scene,pk,eps,choice,refine=True):
    """Original GLS objective, exact original initialization, and objective-only refinement.

    Nodal coordinates are unbounded exactly as in the original solver; output
    clipping is unchanged. Covariance coordinates keep the original field box.
    """
    t0=time.perf_counter();los,state=o.objective('gls160')
    mu=pk['mu'];C,T,Q=mu.shape;N=float(np.sum(pk['ng']));dtype=torch.float64
    mt=torch.as_tensor(mu@m.IP.T,dtype=dtype);ct=torch.as_tensor(pk['centers'],dtype=dtype)
    rt=torch.as_tensor(pk['rad'],dtype=dtype)
    clock=m.clock_estimate(pk['counts'],eps,list(pk['views']))
    # Original nodal solver applies softmax(log(clock)); preserve that arithmetic.
    if choice['kind']=='covariance':weights=torch.as_tensor(clock[...,1:],dtype=dtype)
    else:weights=torch.softmax(torch.log(torch.as_tensor(clock,dtype=dtype)),dim=-1)[...,1:]
    if choice['kind']=='covariance':
        cfg=p.MODEL[scene]['config'];mean,cov=o.covariance_calibration(pk['errors'],cfg['kind'],cfg['shrink'],cfg['bias'])
        env=dict(o.map_fit.__globals__);env['channel_loss']=los;fn=o.clone(o.map_fit,env)
        raw,old_diag=fn(pk['counts'],mu,pk['rad'],pk['centers'],pk['ng'],eps,list(pk['views']),mean,cov,
            0.,choice['scale'],steps=160,bounds=(pk['lo'],pk['hi']),covariance_kind=cfg['kind'],clock_cut=True)
        base=mu+mean;base_t=torch.as_tensor(base,dtype=dtype)
        shape=base.shape;xold=(raw-base).ravel();initial=(np.clip(base,pk['lo'][:,None,None],pk['hi'][:,None,None])-base).ravel()
        precision=torch.as_tensor(np.linalg.inv(cov),dtype=dtype)
        bounds=list(zip(np.broadcast_to(pk['lo'][:,None,None],shape).ravel()-base.ravel(),
            np.broadcast_to(pk['hi'][:,None,None],shape).ravel()-base.ravel()))
        def field_prior(x):
            field=base_t+x;flat=x.reshape(C,T*Q)
            prior=choice['scale']*torch.einsum('ci,cij,cj->c',flat,precision,flat).mean()/(2*N*T)
            return field,prior
    else:
        env=dict(m.fit.__globals__);env['channel_loss']=los;fn=o.clone(m.fit,env)
        base=mu if choice['base']=='innovation' else np.zeros_like(mu)
        var=pk['pvar'] if choice['base']=='innovation' else np.ones_like(pk['pvar'])
        raw,old_diag=fn(pk['counts'],base,pk['rad'],pk['centers'],pk['ng'],var,eps,list(pk['views']),
            choice['rank'],0.,steps=160,reg=choice['scale']/(2*N),clock_cut=True)
        rank=choice['rank'];gb=m.NODAL_GRID[:,:rank];qb=torch.as_tensor(m.NODAL_Q[:,:rank],dtype=dtype)
        encoder_mu=np.asarray(pk['centers'][:,:,0])@np.linalg.pinv(m.IP.T)
        initial=((encoder_mu-base)@np.linalg.pinv(gb).T).ravel()
        xold=old_diag['coeff'].ravel();shape=old_diag['coeff'].shape;bounds=None
        base_t=torch.as_tensor(base,dtype=dtype);gb_t=torch.as_tensor(gb,dtype=dtype)
        variance=torch.as_tensor(var,dtype=dtype)
        variance=variance[:,None,None] if variance.ndim==1 else variance[:,:,None]
        def field_prior(x):
            delta=torch.einsum('ctk,qk->ctq',x,qb)
            prior=(choice['scale']/(2*N))*(delta.square()/variance).mean()
            return base_t+torch.einsum('ctk,qk->ctq',x,gb_t),prior
    old_seconds=time.perf_counter()-t0
    mat=torch.as_tensor(m.IP,dtype=dtype)
    scale=N*C*T
    def fun(flat):
        x=torch.tensor(np.asarray(flat).reshape(shape),dtype=dtype,requires_grad=True)
        field,prior=field_prior(x)
        prob=m.law(field@mat.T,mt,rt,ct,weights,eps,list(pk['views']))
        val=(los(prob,pk['counts'],pk['ng'],0.,'global')+prior)*scale
        val.backward()
        return float(val.detach()),x.grad.numpy().ravel().copy()
    old_obj,old_grad=fun(xold)
    def pg(x,g):
        if bounds is None:return float(np.max(abs(g)))
        lo,hi=np.array(bounds).T
        return float(np.max(abs(x-np.clip(x-g,lo,hi))))
    best=(old_obj,xold.copy());attempts=[];st=time.perf_counter()
    if refine:
        starts=[xold,initial,np.zeros_like(initial)]
        for start in starts:
            if bounds is not None:
                lo,hi=np.array(bounds).T;start=np.clip(start,lo,hi)
            sol=minimize(fun,start,jac=True,method='L-BFGS-B',bounds=bounds,
                options=dict(maxiter=800,ftol=1e-12,gtol=1e-8,maxls=40))
            val,grad=fun(sol.x)
            attempts.append(dict(objective=val,iterations=int(sol.nit),evaluations=int(sol.nfev),
                success=bool(sol.success),message=str(sol.message),projected_gradient=pg(sol.x,grad)))
            if np.isfinite(val) and val<best[0]:best=(val,sol.x.copy())
    val,grad=fun(best[1])
    with torch.no_grad():strict=field_prior(torch.as_tensor(best[1].reshape(shape),dtype=dtype))[0].numpy()
    old=np.clip(raw,pk['lo'][:,None,None],pk['hi'][:,None,None])
    new=np.clip(strict,pk['lo'][:,None,None],pk['hi'][:,None,None])
    diag=dict(original_objective=old_obj,refined_objective=val,objective_decrease=old_obj-val,
        original_projected_gradient=pg(xold,old_grad),refined_projected_gradient=pg(best[1],grad),
        objective_scale=scale,old_seconds=old_seconds,refinement_seconds=time.perf_counter()-st,
        attempts=attempts,global_optimality_claimed=False,configuration=choice,
        same_original_objective=True,nodal_postclip_only=choice['kind']!='covariance')
    return old,new,diag
