from common import *
import math
from torch import nn

CUTS=[np.array([0.,.25,.5,.75,1.]),np.array([0.,.125,.375,.625,1.])]
ATOMS=np.unique(np.r_[CUTS[0],CUTS[1]])
MID=(ATOMS[:-1]+ATOMS[1:])/2
U,UR=np.linalg.qr(np.polynomial.legendre.legvander(2*MID-1,6))
X,W=np.polynomial.legendre.leggauss(8)
INTEGRATION_CUTS=np.unique(np.r_[ATOMS,np.linspace(0,1,8)])
QU=np.concatenate([(X+1)/2*(r-l)+l for l,r in zip(INTEGRATION_CUTS[:-1],INTEGRATION_CUTS[1:])])
QW=np.concatenate([W/2*(r-l) for l,r in zip(INTEGRATION_CUTS[:-1],INTEGRATION_CUTS[1:])])
ATOM_INDEX=np.minimum(6,np.searchsorted(ATOMS,QU,side='right')-1)
PBI=np.stack([4*(1-QU)**3,12*QU*(1-QU)**2,12*QU**2*(1-QU),4*QU**3],axis=1)
GRID=np.linspace(0,1,8)
def interp_matrix(x,grid=GRID):
 out=np.zeros((len(x),len(grid)))
 for i,q in enumerate(x):
  j=min(len(grid)-2,max(0,np.searchsorted(grid,q)-1));a=(q-grid[j])/(grid[j+1]-grid[j]);out[i,j]=1-a;out[i,j+1]=a
 return out
IP=interp_matrix(QU)
GI=np.minimum(6,np.searchsorted(ATOMS,GRID,side='right')-1)
POLY_Q=np.polynomial.legendre.legvander(2*QU-1,6)@np.linalg.inv(UR)
POLY_GRID=np.polynomial.legendre.legvander(2*GRID-1,6)@np.linalg.inv(UR)
NODAL_GRID=np.linalg.qr(np.polynomial.legendre.legvander(2*GRID-1,7))[0]
NODAL_Q=IP@NODAL_GRID

def clock_matrix(eps,view):
 q=1/(np.exp(eps)+9);lam=1-10*q
 b=np.minimum(3,np.searchsorted(CUTS[view],QU,side='right')-1)
 mass=np.stack([(QW[:,None]*PBI*(b==j)[:,None]).sum(axis=0) for j in range(4)])
 out=np.full((5,5),2*q);out[4,0]+=lam;out[:4,1:]+=lam*mass
 return out

def clock_estimate(counts,eps,views):
 # counts C x T x G x 10; group-specific density handles group heterogeneity.
 freq=counts.reshape(*counts.shape[:-1],5,2).sum(axis=-1).astype(float)
 freq/=np.maximum(freq.sum(axis=-1,keepdims=True),1)
 out=[]
 for g,v in enumerate(views):
  mat=clock_matrix(eps,v);f=freq[:,:,g];wt=np.full((*f.shape[:-1],5),.2)
  for _ in range(75):
   prob=wt@mat.T
   wt*=np.einsum('...j,ji->...i',f/np.maximum(prob,1e-12),mat)
   wt=np.maximum(wt,1e-7);wt/=wt.sum(axis=-1,keepdims=True)
  out.append(wt)
 return np.stack(out,axis=2)

def law_quadrature(F,mu,rad,centers,weights,eps,views):
 # F C,T,Q quadrature; density subweights C,T,G,4.
 q=1/(math.exp(eps)+9);lam=1-10*q
 basis=torch.as_tensor(PBI,dtype=F.dtype);qw=torch.as_tensor(QW,dtype=F.dtype)
 rho=weights.sum(dim=-1)
 den=torch.einsum('ctgi,qi->ctgq',weights,basis)
 rr=torch.clamp((F[:,:,None,:]-centers)/rad[:,:,:,None],-1,1)
 result=[]
 for g,v in enumerate(views):
  b=np.minimum(3,np.searchsorted(CUTS[v],QU,side='right')-1)
  parts=[]
  for j in range(4):
   mask=torch.as_tensor(b==j,dtype=F.dtype)*qw
   mass=(den[:,:,g]*mask).sum(dim=-1);val=(den[:,:,g]*rr[:,:,g]*mask).sum(dim=-1)
   parts.extend([q+lam*(mass+val)/2,q+lam*(mass-val)/2])
  parts.extend([q+lam*(1-rho[:,:,g])/2,q+lam*(1-rho[:,:,g])/2])
  result.append(torch.stack(parts,dim=-1))
 return torch.stack(result,dim=2)

def law(F,mu,rad,centers,weights,eps,views,piecewise_linear=True):
 if not piecewise_linear:return law_quadrature(F,mu,rad,centers,weights,eps,views)
 # Both nodal fields and atom-wise residual fields are linear on the public
 # union of query nodes and partition boundaries. Split every clipping root.
 # Bernstein-3 density times a clipped linear response is then degree <=4;
 # three-node Gauss quadrature integrates it exactly (up to arithmetic error).
 dtype=F.dtype;C,T=F.shape[:2];G=len(views);P=len(INTEGRATION_CUTS)-1
 xu=QU.reshape(P,8);left=torch.as_tensor(INTEGRATION_CUTS[:-1],dtype=dtype);right=torch.as_tensor(INTEGRATION_CUTS[1:],dtype=dtype)
 residual=((F[:,:,None,:]-centers)/rad[:,:,:,None]).reshape(C,T,G,P,8)
 first=torch.as_tensor(xu[:,0],dtype=dtype);last=torch.as_tensor(xu[:,-1],dtype=dtype)
 slope=(residual[...,7]-residual[...,0])/(last-first)
 intercept=residual[...,0]-slope*first
 safe=torch.where(slope.abs()>1e-12,slope,torch.ones_like(slope))
 l=left.expand(C,T,G,P);r=right.expand(C,T,G,P)
 roots=[torch.where(slope.abs()>1e-12,((s-intercept)/safe).clamp(min=left,max=right),l) for s in [-1.,1.]]
 knots=torch.stack([l,roots[0],roots[1],r],dim=-1).sort(dim=-1).values.detach()
 # Moving-boundary derivative terms cancel because clip is continuous.
 a=knots[...,:-1];b=knots[...,1:];xx,ww=np.polynomial.legendre.leggauss(3)
 xx=torch.as_tensor(xx,dtype=dtype);ww=torch.as_tensor(ww,dtype=dtype)
 u=a[...,None]+(b-a)[...,None]*(xx+1)/2;qw=(b-a)[...,None]*ww/2
 beta=torch.stack([4*(1-u)**3,12*u*(1-u)**2,12*u*u*(1-u),4*u**3],dim=-1)
 density=(beta*weights[:,:,:,None,None,None,:]).sum(dim=-1)
 response=torch.clamp(slope[...,None,None]*u+intercept[...,None,None],-1,1)
 val_piece=(qw*density*response).sum(dim=(-1,-2))
 fixed_density=torch.einsum('ctgi,qi->ctgq',weights,torch.as_tensor(PBI,dtype=dtype))
 mass_piece=(fixed_density*torch.as_tensor(QW,dtype=dtype)).reshape(C,T,G,P,8).sum(dim=-1)
 q=1/(math.exp(eps)+9);lam=1-10*q;rho=weights.sum(dim=-1);result=[]
 for g,view in enumerate(views):
  bins=np.minimum(3,np.searchsorted(CUTS[view],(INTEGRATION_CUTS[:-1]+INTEGRATION_CUTS[1:])/2,side='right')-1);parts=[]
  for j in range(4):
   ix=torch.as_tensor(bins==j);mass=mass_piece[:,:,g,ix].sum(-1);value=val_piece[:,:,g,ix].sum(-1)
   parts.extend([q+lam*(mass+value)/2,q+lam*(mass-value)/2])
  parts.extend([q+lam*(1-rho[:,:,g])/2]*2);result.append(torch.stack(parts,dim=-1))
 return torch.stack(result,dim=2)

def profile_np(p,f,a):
 floor=(1-a[...,None])*p
 # Exact active-set water filling. Bisection at a=0 was numerically unstable:
 # sum(floor)=1 and roundoff could collapse its dual multiplier to zero.
 ratio=floor/np.maximum(f,1e-300);order=np.argsort(ratio,axis=-1)
 fs=np.take_along_axis(f,order,axis=-1);ls=np.take_along_axis(floor,order,axis=-1)
 rs=np.take_along_axis(ratio,order,axis=-1)
 remaining=floor.sum(axis=-1,keepdims=True)-np.cumsum(ls,axis=-1)
 candidates=(1-remaining)/np.maximum(np.cumsum(fs,axis=-1),1e-300)
 next_ratio=np.concatenate([rs[...,1:],np.full((*rs.shape[:-1],1),np.inf)],axis=-1)
 eligible=(candidates>=rs-1e-12)&(candidates<=next_ratio+1e-12)
 at=np.argmax(eligible,axis=-1)
 c=np.take_along_axis(candidates,at[...,None],axis=-1)[...,0]
 c=np.where(a<=1e-12,1/np.maximum((f/np.maximum(p,1e-300)).max(axis=-1),1e-12),c)
 c=np.maximum(c,1e-12)
 obs=np.maximum(floor,c[...,None]*f)
 active=floor>=c[...,None]*f
 lag=np.maximum(1/c[...,None]-f/np.maximum(obs,1e-12),0)*active
 loss=(f*(np.log(np.maximum(f,1e-12))-np.log(np.maximum(obs,1e-12)))).sum(axis=-1)
 grad=(1-a[...,None])*lag
 gain=(p*lag).sum(axis=-1)
 return loss,grad,gain

def global_profile(p,f,ng,alpha):
 # Convex inner contamination allocation; one budget across report groups.
 frac=np.asarray(ng)/sum(ng)
 req=np.maximum(0,1-np.min(f/np.maximum(p,1e-12),axis=-1))
 target=np.minimum(alpha,(req*frac).sum(axis=-1))
 # Within an active floor set, P=sum(p_active), F=sum(f_active), s=1-a.
 # gain=P*(1-F)/(1-s*P)-F/s. Its inverse is one quadratic root;
 # enumerate the ten ordered active sets rather than an inner bisection.
 order=np.argsort(-p/np.maximum(f,1e-300),axis=-1)
 ps=np.take_along_axis(p,order,axis=-1);fs=np.take_along_axis(f,order,axis=-1)
 rs=ps/np.maximum(fs,1e-300)
 pc=np.cumsum(ps,axis=-1)[...,:-1];fc=np.cumsum(fs,axis=-1)[...,:-1]
 gain0=np.maximum(0,(f/np.maximum(p,1e-12)).max(axis=-1)-1)
 def allocate(lam):
  ll=lam[...,None,None];root=np.sqrt((pc-ll)**2+4*ll*pc*fc)
  positive=(ll-pc+root)/np.maximum(2*ll*pc,1e-300)
  negative=2*fc/np.maximum(pc-ll+root,1e-300)
  s=np.where(ll>pc,positive,negative)
  s=np.where(ll<1e-14,fc/np.maximum(pc,1e-300),s)
  s=np.clip(s,1-req[...,None],1.)
  ratio=(1-s*pc)/np.maximum(s*(1-fc),1e-300)
  valid=(ratio<=rs[...,:-1]+1e-9)&(ratio>=rs[...,1:]-1e-9)
  at=np.argmax(valid,axis=-1);aa=1-np.take_along_axis(s,at[...,None],axis=-1)[...,0]
  return np.where(gain0<=lam[...,None]+1e-12,0.,aa)
 low=np.zeros(p.shape[:-2]);high=gain0.max(axis=-1)+1e-9
 for _ in range(30):
  lam=(low+high)/2;aa=allocate(lam);used=(aa*frac).sum(axis=-1)
  low=np.where(used>target,lam,low);high=np.where(used<=target,lam,high)
 aa=allocate(high)
 aa=np.where((req*frac).sum(axis=-1)[...,None]<=alpha,req,aa)
 # Budget feasibility under finite bisection; slight contraction of allocation.
 used=(aa*frac).sum(axis=-1)
 aa*=np.minimum(1.,target/np.maximum(used,1e-12))[...,None]
 loss,grad,_=profile_np(p,f,aa)
 return (loss*frac).sum(axis=-1),grad*frac[None,None,:,None],aa

def channel_loss(p,counts,ng,alpha=0.,mode='global'):
 ft=torch.as_tensor(counts/counts.sum(axis=-1,keepdims=True),dtype=p.dtype)
 frac=torch.as_tensor(np.asarray(ng)/sum(ng),dtype=p.dtype)
 if alpha<=0:return (-(ft*torch.log(p.clamp_min(1e-12))).sum(dim=-1)*frac).sum(dim=-1).mean()
 pp=p.detach().numpy();ff=ft.numpy()
 if mode=='global':val,grad,_=global_profile(pp,ff,ng,alpha)
 else:
  aa=np.broadcast_to(np.minimum(.95,alpha*sum(ng)/np.asarray(ng)),pp.shape[:-1])
  vv,grad,_=profile_np(pp,ff,aa);val=(vv*np.asarray(ng)/sum(ng)).sum(axis=-1);grad*=np.asarray(ng)[None,None,:,None]/sum(ng)
 gt=torch.as_tensor(grad,dtype=p.dtype)
 surrogate=(p*gt).sum(dim=(-1,-2)).mean()
 return surrogate+(torch.as_tensor(val,dtype=p.dtype).mean()-surrogate).detach()

def fit(counts,mu,rad,centers,ng,pvar,eps,views,rank=4,alpha=0.,steps=80,reg=None,profile='global',basis='nodal',clock_cut=False,clock_override=None):
 C,T=mu.shape[:2];dtype=torch.float64
 if reg is None:reg=1/(2*sum(ng))
 mt=torch.as_tensor(mu@IP.T,dtype=dtype);rt=torch.as_tensor(rad,dtype=dtype);ct=torch.as_tensor(centers,dtype=dtype)
 clock=clock_estimate(counts,eps,views) if clock_override is None else clock_override;w0=clock[...,1:]
 logits=nn.Parameter(torch.log(torch.as_tensor(clock,dtype=dtype)))
 qbasis=NODAL_Q if basis=='nodal' else POLY_Q if basis=='polynomial' else U[ATOM_INDEX]
 gbasis=NODAL_GRID if basis=='nodal' else POLY_GRID if basis=='polynomial' else U[GI]
 # The level candidate needs a public initialization inside the informative
 # clipping region. Its prior center stays unchanged; no test label is used.
 encoder_mu=np.asarray(centers[:,:,0])@np.linalg.pinv(IP.T)
 initial=(encoder_mu-mu)@np.linalg.pinv(gbasis[:,:rank]).T
 coeff=nn.Parameter(torch.as_tensor(initial,dtype=dtype));uu=torch.as_tensor(qbasis[:,:rank],dtype=dtype)
 var=torch.as_tensor(pvar,dtype=dtype);var=var[:,None,None] if var.ndim==1 else var[:,:,None]
 opt=torch.optim.Adam([coeff] if clock_cut else [coeff,logits],lr=.06)
 for _ in range(steps):
  delta=torch.einsum('ctk,qk->ctq',coeff,uu);field=mt+delta
  weights=torch.softmax(logits,dim=-1)[...,1:]
  p=law(field,mt,rt,ct,weights,eps,views,piecewise_linear=basis!='polynomial')
  loss=channel_loss(p,counts,ng,alpha,profile)+reg*(delta.square()/var).mean()
  opt.zero_grad();loss.backward();opt.step()
 field_grid=mu+np.einsum('ctk,qk->ctq',coeff.detach().numpy(),gbasis[:,:rank])
 return field_grid,dict(coeff=coeff.detach().numpy(),weights=torch.softmax(logits,dim=-1).detach().numpy()[...,1:])

def adaptive_fit(counts,mu,rad,centers,ng,pvar,eps,views,alpha=0.,steps=160,reg=None,seed=13,maxrank=8,basis='nodal',clock_cut=True,dual_base=True):
 rng=np.random.default_rng(seed);train=np.empty_like(counts);val=np.empty_like(counts)
 for idx in np.ndindex(counts.shape[:-1]):
  train[idx]=rng.multivariate_hypergeometric(counts[idx].astype(int),int(.8*counts[idx].sum()))
 val=counts-train;ng_train=train[0,0].sum(axis=-1);ng_val=val[0,0].sum(axis=-1)
 candidates=[];scores=[]
 mt=torch.tensor(mu@IP.T,dtype=torch.float64);rt=torch.tensor(rad,dtype=torch.float64);ct=torch.tensor(centers,dtype=torch.float64)
 # Honest predictive output scoring, conditional on fresh privatization split.
 # Rank selection is postprocessing; robust final fit uses total global cap.
 shared_clock=clock_estimate(counts,eps,views);vc=shared_clock[...,1:]
 qb=NODAL_Q if basis=='nodal' else POLY_Q if basis=='polynomial' else U[ATOM_INDEX]
 for mode in (['innovation','level'] if dual_base else ['innovation']):
  base=mu if mode=='innovation' else np.zeros_like(mu)
  bv=pvar if mode=='innovation' else np.ones_like(pvar)
  for rank in [r for r in [1,2,4,7,8] if r<=maxrank]:
   pred,diag=fit(train,base,rad,centers,ng_train,bv,eps,views,rank,0.,steps,reg,basis=basis,clock_cut=clock_cut,clock_override=shared_clock if clock_cut else None)
   delta=np.einsum('ctk,qk->ctq',diag['coeff'],qb[:,:rank]);field=torch.tensor(base@IP.T)+torch.tensor(delta)
   pp=law(field,mt,rt,ct,torch.tensor(vc),eps,views,piecewise_linear=basis!='polynomial').detach().numpy()
   f=val/val.sum(axis=-1,keepdims=True)
   dev=-(f*np.log(np.maximum(pp,1e-12))*ng_val[None,None,:,None]).sum(axis=(-1,-2))
   score=dev+rank+(1 if mode=='level' else 0)
   candidates.append((rank,mode,pred,diag));scores.append(score)
 choose=np.argmin(np.stack(scores),axis=0);out=np.empty_like(mu)
 for k,(rank,mode,_,_) in enumerate(candidates):
  if not np.any(choose==k):continue
  base=mu if mode=='innovation' else np.zeros_like(mu);bv=pvar if mode=='innovation' else np.ones_like(pvar)
  pred,_=fit(counts,base,rad,centers,ng,bv,eps,views,rank,alpha,steps,reg,basis=basis,clock_cut=clock_cut if alpha<=0 else False)
  out[choose==k]=pred[choose==k]
 return out,dict(selected_rank=np.take([c[0] for c in candidates],choose).tolist(),selected_base=np.take([c[1] for c in candidates],choose).tolist(),heldout_scores=np.stack(scores).tolist())
