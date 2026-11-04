"""Public predictive covariance selects a measurement design BEFORE sensing.
No current private observation, true participation rate, or test field is read.
Both candidate channels fit a four-bit field (10 or16 response symbols).
"""
from common import *
from mechanism import CUTS,ATOMS,QU,QW,PBI,IP,NODAL_Q,NODAL_GRID
from residual_prior import install_for_scene
import data_and_prior as data_module

def public_covariance(scene,seed,checkpoint):
 install_for_scene(scene);d=data_module.scene_data(scene);C=d['y'].shape[1];net=data_module.TimePrior(C)
 net.load_state_dict(torch.load(checkpoint,weights_only=True));net.eval();errors=[]
 for s in np.unique(np.linspace(d['te']+1,d['ve']-9,25,dtype=int)):
  truth,mu=data_module.episode(d,net,int(s),8);errors.append(np.einsum('ctq,qk->ctk',truth-mu,NODAL_GRID[:,:7]))
 e=np.array(errors);cov=np.einsum('bctk,bctl->ctkl',e,e)/len(e)
 # Public finite-sample shrinkage; floors prevent an overconfident design.
 diag=np.zeros_like(cov)
 for k in range(7):diag[...,k,k]=cov[...,k,k]
 return .8*cov+.2*diag+.03*np.eye(7)[None,None]

def efficient_information(mu,rad,centers,ng,epsilon,fine=False):
 cuts=[ATOMS,ATOMS] if fine else CUTS;views=[0,0] if fine else [0,0,1,1];D=16 if fine else 10
 q=1/(np.exp(epsilon)+D-1);lam=1-D*q;w=np.ones(4)*.125;density=PBI@w
 cq=mu@IP.T;ic=np.zeros((7,7));correction=np.zeros_like(ic)
 for g,view in enumerate(views):
  K=len(cuts[view])-1;binid=np.minimum(K-1,np.searchsorted(cuts[view],QU,side='right')-1)
  r=np.clip((cq-centers[g])/rad[g],-1,1);j=np.zeros((D,11));p=np.full(D,q)
  for b in range(K):
   a=QW*(binid==b);mass=(a*density).sum();value=(a*density*r).sum()
   field=(a*density)@NODAL_Q[:,:7]/rad[g]
   beta_mass=a@PBI;beta_value=(a*r)@PBI
   for s,sign in enumerate([1,-1]):
    row=2*b+s;p[row]+=lam*(mass+sign*value)/2;j[row,:7]=sign*lam*field/2;j[row,7:]=lam*(beta_mass+sign*beta_value)/2
  p[-2:]+=lam*(1-w.sum())/2;j[-2:,7:]=-lam/2
  information=ng[g]*(j.T*(1/p))@j;icc=information[:7,:7];icw=information[:7,7:];iww=information[7:,7:]
  ic+=icc;correction+=icw@np.linalg.pinv(iww,rcond=1e-10)@icw.T
 result=(ic-correction);result=(result+result.T)/2;ev,u=np.linalg.eigh(result)
 return (u*np.maximum(ev,0))@u.T

def choose_protocol(mu,rad10,centers10,ng10,rad16,centers16,ng16,epsilon,cov):
 C,T=mu.shape[:2];choice=np.zeros((C,T),dtype=int);risks=np.empty((C,T,2))
 for c in range(C):
  for t in range(T):
   for mode,(rad,centers,ng) in enumerate([(rad10,centers10,ng10),(rad16,centers16,ng16)]):
    inf=efficient_information(mu[c,t],rad[c,t],centers[c,t],ng,epsilon,mode==1)
    risks[c,t,mode]=np.trace(np.linalg.inv(np.linalg.inv(cov[c,t])+inf))/8
   choice[c,t]=int(np.argmin(risks[c,t]))
 return choice,risks
