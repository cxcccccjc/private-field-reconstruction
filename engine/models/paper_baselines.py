"""Paper-named baselines. Full modules, equations and numerical ports documented.

OSCAR (TKDE2026): BerRR, SpaIE, private value upload, LapCRH.
NANO (TMC2026): MixTD exact mixture likelihood, CUD and budget/reuse ledger.
TIME-DMF/TTDI: original-author networks, original masked MSE/trust-weighted loss.
The unified-event input adapter is shared and explicitly recorded separately.
"""
from common import *
import math,time
from torch import nn
from scipy.special import logsumexp
from scipy.optimize import minimize
from author_models import timedmf,ttdi
from mechanism import *

def weighted_median(x,w):
 idx=np.argsort(x);x=x[idx];w=w[idx];return x[np.searchsorted(np.cumsum(w),.5*w.sum())]

def lapcrh(y,mask,maxiter=60,interpretation='piecewise'):
 # Piecewise nonnegative response: paper Eq13 for l<1, Eq14 for l>=1.
 # Avoid the unbounded log at zero in the literal printed Eq14.
 M,K=y.shape;truth=np.array([np.median(y[mask[:,j],j]) if mask[:,j].any() else 0 for j in range(K)])
 for _ in range(maxiter):
  l=np.abs(y-truth);cost=(l if interpretation=='laplace-mle' else l+math.sqrt(K)*np.log(np.maximum(l,1.)))*mask
  sums=cost.sum(axis=1);sums=np.maximum(sums,1e-8)
  weights=-np.log(sums/sums.sum());previous=truth.copy()
  for j in range(K):
   keep=mask[:,j]
   if not keep.any():continue
   # Numerical minimization of the stated piecewise objective, not Eq15's
   # unstable reciprocal-value approximation. Candidate knots/weighted median.
   xx=y[keep,j];ww=weights[keep]
   candidates=np.r_[weighted_median(xx,ww),np.quantile(xx,np.linspace(0,1,41)),truth[j]]
   ll=np.abs(xx[:,None]-candidates[None,:])
   obj=((ll if interpretation=='laplace-mle' else ll+math.sqrt(K)*np.log(np.maximum(ll,1)))*ww[:,None]).sum(axis=0)
   truth[j]=candidates[np.argmin(obj)]
  if np.max(np.abs(truth-previous))<.001:break
 return truth,weights

def oscar(values,presence,epsilon=4.,seed=11,rank=8,epochs=160,attack=None,interpretation='piecewise',value_sensitivity=2.):
 # One event/window can change two participation coordinates. RR epsilon/4
 # per bit bounds the whole mask by epsilon/2. Value l1 sensitivity is 2.
 M,T,K=values.shape;rng=np.random.default_rng(seed);bit_eps=epsilon/4
 p=1/(1+math.exp(-bit_eps));q=1-p
 rr=np.where(rng.random(presence.shape)<p,presence,1-presence)
 bad=np.zeros(M,dtype=bool) if attack is None else attack
 rr[bad]=1
 zz=rr.reshape(M,T*K).astype(float);eta=np.clip((zz.sum(axis=0)-M*q)/(p-q),0,M)
 p1=eta/M*p+(1-eta/M)*q
 torch.manual_seed(seed);u=nn.Parameter(torch.randn(M,rank,dtype=torch.float64)*.05);v=nn.Parameter(torch.randn(rank,T*K,dtype=torch.float64)*.05)
 zt=torch.tensor(zz);base=torch.tensor(p1)[None,:]
 opt=torch.optim.Adam([u,v],lr=.035)
 for _ in range(epochs):
  prob=.5*torch.sigmoid(u@v)+.5*base
  loss=-(zt*torch.log(prob)+(1-zt)*torch.log1p(-prob)).sum()+.001*(torch.linalg.vector_norm(u)+torch.linalg.vector_norm(v))
  opt.zero_grad();loss.backward();opt.step()
 score=torch.sigmoid(u@v).detach().numpy()
 # Exact optimizer of paper Eq11, equivalent objective to SpaIE implicit
 # enumeration. Binary-cardinality objective is additive once k is fixed.
 order=np.argsort(-score.ravel());linear=1-2*score.ravel()[order]+.001
 cs=np.r_[0,np.cumsum(linear)];k=np.arange(cs.size);obj=cs+(k-eta.sum())**2
 take=int(np.argmin(obj));mask=np.zeros(score.size,dtype=bool);mask[order[:take]]=True;mask=mask.reshape(M,T*K)
 # Vector Laplace sensitivity2 / epsilon_value(epsilon/2), fixed padded upload.
 noisy=values.reshape(M,T*K)+rng.laplace(0,2*value_sensitivity/epsilon,size=(M,T*K))
 if bad.any():noisy[bad]+=1.2
 truth,weights=lapcrh(noisy,mask,interpretation=interpretation)
 return truth.reshape(T,K),dict(mask_density=float(mask.mean()),iterations=epochs,selected_cardinality=take,worker_weights=weights.tolist(),LapCRH_numerical_interpretation=interpretation)

def mix_td(y,mask,previous=None,alpha=.5,iterations=30):
 M,K=y.shape;truth=np.array([np.mean(y[mask[:,j],j]) if mask[:,j].any() else 0 for j in range(K)]) if previous is None else previous.copy()
 sigma=np.ones(M)
 for _ in range(iterations):
  residual=y-truth
  sigma=np.maximum(.15,np.sqrt(((residual**2)*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1)))
  old=truth.copy()
  for j in range(K):
   keep=mask[:,j]
   if not keep.any():continue
   x=y[keep,j];s=sigma[keep]
   def objective(t):
    l=x-t[0];gauss=-.5*(l/s)**2-np.log(s)-.5*math.log(2*math.pi)+math.log(alpha)
    scale=2*s*s;lap=-np.abs(l)/scale-np.log(2*scale)+math.log(1-alpha)
    return -logsumexp(np.stack([gauss,lap]),axis=0).sum()
   rr=minimize(objective,[truth[j]],method='Nelder-Mead',options={'maxiter':80,'xatol':1e-5})
   truth[j]=rr.x[0]
  if np.max(np.abs(truth-old))<.001:break
 weights=-np.log(sigma/np.maximum(sigma.sum(),1e-12))
 return truth,weights

def nano(values,presence,total_epsilon,seed=11,eta=.001,window=7,attack=None):
 # Original value-private streaming track; public task/participation timing.
 # Native protocol scope is kept explicit; not mislabeled full-event LDP.
 M,T,K=values.shape;rng=np.random.default_rng(seed);bank=0.;prev=None;weight_history=[];rows=[];ledger=[]
 for t in range(T):
  bank+=total_epsilon/T
  if t==0 or t%window==0:update=True
  elif len(weight_history)>=2:
   a=weight_history[-1]/weight_history[-1].sum();b=weight_history[-2]/weight_history[-2].sum();update=np.max(np.abs(a-b))>eta
  else:update=False
  if update:
   noisy=values[:,t]+rng.laplace(0,1/bank,size=(M,K))
   if attack is not None:noisy[np.asarray(attack,dtype=bool)]+=1.2
   tr,ww=mix_td(noisy,presence[:,t].astype(bool),prev)
   prev=tr;weight_history.append(ww);spent=bank;bank=0.
  else:spent=0.
  rows.append(prev.copy());ledger.append(dict(window=t,released=update,epsilon=spent))
 return np.array(rows),dict(ledger=ledger,epsilon_spent=sum(x['epsilon'] for x in ledger),
  CUD='last two privately released worker weights; mandatory horizon w; no access to raw current data during skipped periods')

def private_observations(counts,mu,rad,centers,epsilon,views):
 clock=clock_estimate(counts,epsilon,views);w=clock[...,1:];rho=w.sum(axis=-1)
 basis=PBI;density=np.einsum('ctgi,qi->ctgq',w,basis)
 masks=[];weight=[];phi=[]
 q=1/(np.exp(epsilon)+9);lam=1-10*q;freq=counts/counts.sum(axis=-1,keepdims=True)
 for g,v in enumerate(views):
  bn=np.minimum(3,np.searchsorted(CUTS[v],QU,side='right')-1)
  mm=np.stack([QW*(bn==j) for j in range(4)])
  aa=density[:,:,g,:,None]*mm.T[None,None,:,:]
  mass=aa.sum(axis=2);aa=aa/np.maximum(mass[:,:,None,:],1e-9)
  ph=(freq[:,:,g,::2][:,:,:4]-freq[:,:,g,1::2][:,:,:4])/(lam*np.maximum(mass,1e-5))
  phi.append(np.clip(ph,-1,1));weight.append(np.clip(mass,.002,1));masks.append(aa.transpose(0,1,3,2))
 return np.stack(phi,2),np.stack(weight,2),np.stack(masks,2),clock

def train_neural(name,counts,mu,rad,centers,epsilon,views,epochs=500,lr=.001,seed=11,trust=None,times=None,base_mode='innovation',output_reg=.002,weight_decay=.001,dropout=.05):
 C,T,Q=mu.shape;n= T*Q;torch.manual_seed(seed)
 phi,weight,operator,clock=private_observations(counts,mu,rad,centers,epsilon,views)
 target=torch.tensor(phi,dtype=torch.float32);wt=torch.tensor(weight,dtype=torch.float32);op=torch.tensor(operator,dtype=torch.float32)
 ip=torch.tensor(IP,dtype=torch.float32);ct=torch.tensor(centers,dtype=torch.float32);rt=torch.tensor(rad,dtype=torch.float32)
 base=mu if base_mode=='innovation' else np.zeros_like(mu)
 mt=torch.tensor(base,dtype=torch.float32)
 # Shared least-squares/private-moment input, not test truth or true timestamps.
 ins=[]
 for c in range(C):
  rr=[]
  for t in range(T):
   A=[];b=[]
   for g in range(len(views)):
    for j in range(4):
     center=centers[c,t,g]
     yy=(phi[c,t,g,j]*rad[c,t,g]+(operator[c,t,g,j]*center).sum())
     A.append(operator[c,t,g,j]@IP);b.append(yy-base[c,t]@(operator[c,t,g,j]@IP))
   sol=np.linalg.solve(np.array(A).T@np.array(A)+.1*np.eye(Q),np.array(A).T@b)
   rr.append(sol)
  ins.append(np.array(rr).ravel())
 inp=torch.tensor(np.array(ins).T,dtype=torch.float32)
 if name=='TIME-DMF':
  net=timedmf(C,n)
  tt=np.arange(T)[:,None]+GRID[None,:] if times is None else (np.asarray(times) if np.asarray(times).ndim==2 else np.asarray(times)[:,None]+GRID[None,:])
  dt=torch.tensor(np.log1p(np.r_[0,np.maximum(np.diff(tt.ravel()),0)]),dtype=torch.float32)
  model_call=lambda:net(dt)[0].T
 elif name=='TTDI':
  net,pt,ps=ttdi(C,n,dropout=dropout)
  for pa in net.parameters():
   if pa.dim()>1:nn.init.xavier_uniform_(pa)
  model_call=lambda:net(inp,pt,ps,1.).squeeze(0)
 else:raise ValueError(name)
 opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=weight_decay)
 best=float('inf');snapshot=None;history=[]
 density=np.einsum('ctgi,qi->ctgq',clock[...,1:],PBI);masses=[]
 for g,v in enumerate(views):
  bins=np.minimum(3,np.searchsorted(CUTS[v],QU,side='right')-1)
  masses.append(np.array([(density[:,:,g]*QW*(bins==j)).sum(-1) for j in range(4)]).transpose(1,2,0))
 mass=torch.tensor(np.maximum(np.stack(masses,axis=2),1e-5),dtype=torch.float32)
 lam=(math.exp(epsilon)-1)/(math.exp(epsilon)+9)
 clock_tensor=torch.tensor(clock[...,1:],dtype=torch.float32)
 for ep in range(epochs):
  delta=model_call().T.reshape(C,T,Q);fq=(mt+delta)@ip.T
  pp=law(fq,None,rt,ct,clock_tensor,epsilon,views)
  pred=(pp[...,:8:2]-pp[...,1:8:2])/(lam*mass)
  ww=wt if trust is None else wt*torch.tensor(trust,dtype=torch.float32).pow(2)
  loss=((pred-target).square()*ww).sum()/ww.sum()+output_reg*delta.square().mean()
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
  x=float(loss.detach());history.append(x)
  if x<best:best=x;snapshot={k:v.detach().clone() for k,v in net.state_dict().items()}
 net.load_state_dict(snapshot);net.eval()
 with torch.no_grad():out=base+model_call().T.reshape(C,T,Q).numpy()
 return out,dict(training_loss=history,best_training_objective=best,parameters=sum(p.numel() for p in net.parameters()),
  implementation='pinned author architecture; shared functional-observation adapter; no raw test truth',epochs=epochs,base_mode=base_mode,output_reg=output_reg,weight_decay=weight_decay)
