"""our: same author TTDI correction architecture, changed private measurement
geometry, count learning and global adversary budget. This shared-backbone
comparison attributes gains to mechanisms rather than a larger network.
"""
from common import *
from author_models import ttdi
from mechanism import *
from paper_baselines import private_observations
import copy

def fit_neural_our(counts,mu,rad,centers,ng,pvar,eps,views,alpha=0.,epochs=350,lr=.001,seed=11,
                   robust='global',adaptive=True,prior=True,reg=.002):
 C,T,Q=mu.shape;torch.manual_seed(seed);rng=np.random.default_rng(seed)
 clock=clock_estimate(counts,eps,views);phi,weight,op,_=private_observations(counts,mu,rad,centers,eps,views)
 # Identical least-squares private input interface to named neural baselines.
 ins=[]
 for c in range(C):
  blocks=[]
  for t in range(T):
   AA=[];yy=[]
   for g in range(len(views)):
    for j in range(4):
     a=op[c,t,g,j]@IP;y=phi[c,t,g,j]*rad[c,t,g]+(op[c,t,g,j]*centers[c,t,g]).sum()
     AA.append(a);yy.append(y-a@mu[c,t])
   aa=np.array(AA);blocks.append(np.linalg.solve(aa.T@aa+.1*np.eye(Q),aa.T@yy))
  ins.append(np.array(blocks).ravel())
 inp=torch.tensor(np.array(ins).T,dtype=torch.float32)
 net,pt,ps=ttdi(C,T*Q,dropout=.05)
 logits=nn.Parameter(torch.log(torch.tensor(clock,dtype=torch.float32)))
 opt=torch.optim.Adam(list(net.parameters())+[logits],lr=lr,weight_decay=.001)
 mt=torch.tensor(mu if prior else np.zeros_like(mu),dtype=torch.float32);muq=mt@torch.tensor(IP,dtype=torch.float32).T
 ct=torch.tensor(centers,dtype=torch.float32);rt=torch.tensor(rad,dtype=torch.float32)
 var=torch.tensor(pvar,dtype=torch.float32);var=var[:,None,None] if var.ndim==1 else var[:,:,None];ipr=torch.tensor(IP,dtype=torch.float32)
 poly=np.polynomial.legendre.legvander(2*GRID-1,7);ub=np.linalg.qr(poly)[0]
 ut=torch.tensor(ub,dtype=torch.float32);ranks=[1,2,4,7];rank=np.full((C,T),7)
 tr=np.empty_like(counts)
 for ix in np.ndindex(counts.shape[:-1]):tr[ix]=rng.multivariate_hypergeometric(counts[ix].astype(int),int(.8*counts[ix].sum()))
 va=counts-tr;nf=tr[0,0].sum(axis=-1);nv=va[0,0].sum(axis=-1)
 vclock=torch.tensor(clock_estimate(va,eps,views)[...,1:],dtype=torch.float32)
 history=[];best=float('inf');state=None
 def raw_delta():return net(inp,pt,ps,1.).squeeze(0).T.reshape(C,T,Q)
 for ep in range(epochs):
  delta=raw_delta();coef=delta@ut;mask=torch.tensor(np.arange(Q)[None,None,:]<rank[:,:,None],dtype=torch.float32)
  dd=(coef*mask)@ut.T if adaptive else delta
  p=law((mt+dd)@ipr.T,muq,rt,ct,torch.softmax(logits,dim=-1)[...,1:],eps,views)
  # Stage1 learns a shared correction; at halfway select per-window degrees
  # using new private reports, then refit with the selected output subspace.
  use=tr if ep<epochs//2 else counts; n_use=nf if ep<epochs//2 else ng
  a=alpha if ep>=epochs//2 and robust!='none' else 0.
  loss=channel_loss(p,use,n_use,a,'global' if robust=='global' else 'independent')+reg*(dd.square()/var).mean()
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(list(net.parameters())+[logits],5);opt.step()
  history.append(float(loss.detach()))
  if ep==epochs//2-1 and adaptive:
   with torch.no_grad():
    delta=raw_delta();cc=delta@ut;sc=[];vf=va/va.sum(axis=-1,keepdims=True)
    for r in ranks:
     mm=torch.tensor(np.arange(Q)<r,dtype=torch.float32);dx=(cc*mm)@ut.T
     pp=law((mt+dx)@ipr.T,muq,rt,ct,vclock,eps,views).numpy()
     sc.append(-(vf*np.log(np.maximum(pp,1e-12))*nv[None,None,:,None]).sum(axis=(-1,-2))+r)
    rank=np.take(ranks,np.argmin(np.stack(sc),axis=0))
  if ep>=epochs//2 and history[-1]<best:
   best=history[-1];state=({k:v.detach().clone() for k,v in net.state_dict().items()},logits.detach().clone())
 net.load_state_dict(state[0]);net.eval()
 with torch.no_grad():
  delta=raw_delta();mask=torch.tensor(np.arange(Q)[None,None,:]<rank[:,:,None],dtype=torch.float32)
  dd=(delta@ut*mask)@ut.T if adaptive else delta;out=(mt+dd).numpy()
 return out,dict(selected_rank=rank.tolist(),training_loss=history,best_objective=best,backbone='same pinned author TTDI',
  distinction='functional categorical likelihood + complementary cohort views + global contamination allocation',
  parameters=sum(p.numel() for p in net.parameters()))
