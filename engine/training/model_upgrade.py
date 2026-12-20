"""Publicly calibrated error covariance + original complete categorical channel.

Nothing here changes the local encoder or its privacy budget. Gaussian MAP and
covariance shrinkage are known tools; the tested contribution is their interface
to hidden-support, clipped full-event private measurements.
"""
from round_common import *
from torch import nn
from mechanism import IP, law, clock_estimate, channel_loss

def covariance_calibration(errors, kind='diagonal', shrink=.5, bias=False):
    # errors = public truth - public forecast, episodes x sites x windows x queries.
    E, C, T, Q = errors.shape
    mean = errors.mean(axis=0) if bias else np.zeros((C,T,Q))
    residual = errors - mean[None]
    diagonal = np.maximum(np.mean(residual**2, axis=0), .03)
    covs=[]
    for c in range(C):
        x=residual[:,c].reshape(E,T*Q)
        empirical=x.T@x/max(E,1)
        if kind=='diagonal': empirical=np.diag(diagonal[c].ravel())
        elif kind=='within-window':
            mask=np.repeat(np.arange(T),Q)
            empirical=empirical*(mask[:,None]==mask[None,:])
        elif kind!='joint': raise ValueError(kind)
        cov=(1-shrink)*empirical+shrink*np.diag(diagonal[c].ravel())
        cov=.5*(cov+cov.T)+np.eye(T*Q)*.003
        covs.append(cov)
    return mean, np.stack(covs)

def map_fit(counts, mu, rad, centers, ng, eps, views, mean, covariance,
            alpha=0., scale=1., steps=160, lr=.045, bounds=None,
            covariance_kind='joint', clock_cut=True, init=None):
    C,T,Q=mu.shape; dtype=torch.float64; N=float(sum(ng))
    base=torch.as_tensor(mu+mean,dtype=dtype)
    delta=nn.Parameter(torch.zeros_like(base) if init is None else torch.as_tensor(init-mu-mean,dtype=dtype))
    if bounds is not None:
        with torch.no_grad():
            lo=torch.as_tensor(bounds[0][:,None,None]); hi=torch.as_tensor(bounds[1][:,None,None])
            delta.copy_(torch.clamp(base+delta,min=lo,max=hi)-base)
    precision=torch.as_tensor(np.linalg.inv(covariance),dtype=dtype)
    clocks=clock_estimate(counts,eps,views)
    logits=nn.Parameter(torch.log(torch.as_tensor(clocks,dtype=dtype)))
    variable_clock=not clock_cut or alpha>0
    opt=torch.optim.Adam([delta,logits] if variable_clock else [delta],lr=lr)
    im=torch.as_tensor(IP,dtype=dtype); mt=torch.as_tensor(mu@IP.T,dtype=dtype)
    ct=torch.as_tensor(centers,dtype=dtype); rt=torch.as_tensor(rad,dtype=dtype)
    fixed_weights=torch.as_tensor(clocks[...,1:],dtype=dtype)
    history=[]; best=float('inf'); state=None
    for step in range(steps):
        field=base+delta
        weights=torch.softmax(logits,dim=-1)[...,1:] if variable_clock else fixed_weights
        prob=law(field@im.T,mt,rt,ct,weights,eps,views)
        # Mean categorical NLL over C,T divided by N. A T*Q-dimensional
        # Gaussian log prior per site must be divided by N*T, not by N*T*Q.
        flat=delta.reshape(C,T*Q)
        prior=torch.einsum('ci,cij,cj->c',flat,precision,flat).mean()/(2*N*T)
        loss=channel_loss(prob,counts,ng,alpha,'global')+scale*prior
        value=float(loss.detach()); history.append(value)
        if value<best:
            best=value; state=(delta.detach().clone(),logits.detach().clone())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([delta,logits],10); opt.step()
        if bounds is not None:
            with torch.no_grad():
                lo=torch.as_tensor(bounds[0][:,None,None]); hi=torch.as_tensor(bounds[1][:,None,None])
                delta.copy_(torch.clamp(base+delta,min=lo,max=hi)-base)
    with torch.no_grad():
        field=base+state[0]
        weights=torch.softmax(state[1],dim=-1)[...,1:] if variable_clock else fixed_weights
        prob=law(field@im.T,mt,rt,ct,weights,eps,views).numpy()
    return field.numpy(),dict(best_objective=best,history=history,covariance_kind=covariance_kind,
                             prior_scale=scale,dimension=T*Q,weights=weights.numpy(),
                             probability=prob,prior_normalization='1/(2*N*T) per-site joint quadratic')
