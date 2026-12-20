"""Complete the inherited GLS solve without changing its statistical objective."""
from runtime import *
from scipy.optimize import minimize

def solve_gls(scene_name,packet_,eps,choice):
    pk=clean_input(packet_);start=time.perf_counter()
    los,state=o.objective('gls160');mu=pk['mu'];C,T,Q=mu.shape;N=float(pk['ng'].sum());dtype=torch.float64
    mt=torch.as_tensor(mu@m.IP.T,dtype=dtype);ct=torch.as_tensor(pk['centers'],dtype=dtype);rt=torch.as_tensor(pk['rad'],dtype=dtype)
    clock=m.clock_estimate(pk['counts'],eps,list(pk['views']))
    weights=torch.as_tensor(clock[...,1:],dtype=dtype) if choice['kind']=='covariance' else torch.softmax(torch.log(torch.as_tensor(clock,dtype=dtype)),dim=-1)[...,1:]
    if choice['kind']=='covariance':
        cfg=p.MODEL[scene_name]['config'];mean,cov=o.covariance_calibration(pk['errors'],cfg['kind'],cfg['shrink'],cfg['bias'])
        env=dict(o.map_fit.__globals__);env['channel_loss']=los;fn=o.clone(o.map_fit,env)
        raw,old_diag=fn(pk['counts'],mu,pk['rad'],pk['centers'],pk['ng'],eps,list(pk['views']),mean,cov,
            0.,choice['scale'],steps=160,bounds=(pk['lo'],pk['hi']),covariance_kind=cfg['kind'],clock_cut=True)
        base=mu+mean;base_t=torch.as_tensor(base,dtype=dtype);shape=base.shape
        xold=(raw-base).ravel();initial=(bounded(base,pk)-base).ravel();precision=torch.as_tensor(np.linalg.inv(cov),dtype=dtype)
        bounds=list(zip(np.broadcast_to(pk['lo'][:,None,None],shape).ravel()-base.ravel(),np.broadcast_to(pk['hi'][:,None,None],shape).ravel()-base.ravel()))
        def field_prior(x):
            flat=x.reshape(C,T*Q)
            return base_t+x,choice['scale']*torch.einsum('ci,cij,cj->c',flat,precision,flat).mean()/(2*N*T)
    else:
        env=dict(m.fit.__globals__);env['channel_loss']=los;fn=o.clone(m.fit,env)
        base=mu if choice['base']=='innovation' else np.zeros_like(mu)
        var=pk['pvar'] if choice['base']=='innovation' else np.ones_like(pk['pvar'])
        raw,old_diag=fn(pk['counts'],base,pk['rad'],pk['centers'],pk['ng'],var,eps,list(pk['views']),choice['rank'],0.,steps=160,reg=choice['scale']/(2*N),clock_cut=True)
        rank=choice['rank'];gb=m.NODAL_GRID[:,:rank];qb=torch.as_tensor(m.NODAL_Q[:,:rank],dtype=dtype)
        encoder_mu=pk['centers'][:,:,0]@np.linalg.pinv(m.IP.T)
        initial=((encoder_mu-base)@np.linalg.pinv(gb).T).ravel();xold=old_diag['coeff'].ravel();shape=old_diag['coeff'].shape;bounds=None
        base_t=torch.as_tensor(base,dtype=dtype);gb_t=torch.as_tensor(gb,dtype=dtype);variance=torch.as_tensor(var,dtype=dtype)
        variance=variance[:,None,None] if variance.ndim==1 else variance[:,:,None]
        def field_prior(x):
            delta=torch.einsum('ctk,qk->ctq',x,qb)
            return base_t+torch.einsum('ctk,qk->ctq',x,gb_t),(choice['scale']/(2*N))*(delta.square()/variance).mean()
    mat=torch.as_tensor(m.IP,dtype=dtype);scale=N*C*T
    def fun(flat):
        x=torch.tensor(np.asarray(flat).reshape(shape),dtype=dtype,requires_grad=True)
        field,prior=field_prior(x);prob=m.law(field@mat.T,mt,rt,ct,weights,eps,list(pk['views']))
        val=(los(prob,pk['counts'],pk['ng'],0.,'global')+prior)*scale;val.backward()
        return float(val.detach()),x.grad.numpy().ravel().copy()
    def project(x):
        if bounds is None:return np.asarray(x).copy()
        lo,hi=np.asarray(bounds).T;return np.clip(x,lo,hi)
    def gap(x,g):
        return float(np.max(abs(g))) if bounds is None else float(np.max(abs(x-project(x-g))))
    starts=[xold,initial,np.zeros_like(initial)];candidates=[];attempts=[]
    for j,x0 in enumerate(starts):
        x0=project(x0)
        if not np.isfinite(x0).all():continue
        value,grad=fun(x0)
        if np.isfinite(value) and np.isfinite(grad).all():candidates.append((value,x0.copy(),'initial_'+str(j)))
        else:continue
        try:
            sol=minimize(fun,x0,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=800,ftol=1e-12,gtol=1e-8,maxls=40))
            val,g=fun(sol.x)
            valid=np.isfinite(val) and np.isfinite(sol.x).all() and np.isfinite(g).all()
            attempts.append(dict(start=j,success=bool(sol.success),objective=val,iterations=int(sol.nit),message=str(sol.message),gradient=gap(sol.x,g)))
            if valid:candidates.append((val,sol.x.copy(),'refined_'+str(j)))
        except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as exc:
            attempts.append(dict(start=j,error=repr(exc)))
    if not candidates:raise FloatingPointError('No finite GLS candidate')
    val,best,origin=min(candidates,key=lambda z:z[0]);value,grad=fun(best)
    with torch.no_grad():pred=field_prior(torch.as_tensor(best.reshape(shape),dtype=dtype))[0].numpy()
    if np.isfinite(xold).all():
        oldval,oldgrad=fun(xold);oldgap=gap(xold,oldgrad)
    else:oldval=None;oldgap=None
    initial_min=min(z[0] for z in candidates if z[2].startswith('initial'))
    assert value<=initial_min+1e-8
    out=bounded(pred,pk);assert np.isfinite(out).all()
    return out,dict(seconds=time.perf_counter()-start,original_objective=oldval,objective=value,
        initial_min_objective=initial_min,original_gradient=oldgap,gradient=gap(best,grad),
        normalized_gradient=gap(best,grad)/scale,objective_scale=scale,origin=origin,attempts=attempts,
        configuration=choice,same_objective=True,global_optimality_claimed=False,nodal_postclip_only=bounds is None)

def fit(scene_name,pk,eps,name,config):
    pk=clean_input(pk)
    if name=='GLS':return solve_gls(scene_name,pk,eps,config)
    out,diag=core.fit(pk,scene_name,eps,dict(partner=name,config=config),strength=.25,hard=False)
    return bounded(out,pk),diag
