"""Direct seven-cell / 16-symbol replacement, also fitting in four bits.
All field priors, complexity selection, robust profiling and optimization are
held identical. Only the per-worker observation channel and cohorts change.
"""
from common import *
import types
source=(B/'mechanism.py').read_text(encoding='utf-8')
source=source.replace('ATOMS=np.unique(np.r_[CUTS[0],CUTS[1]])','ATOMS=np.unique(np.r_[CUTS[0],CUTS[1]])\nCUTS=[ATOMS,ATOMS]')
source=source.replace('np.exp(eps)+9','np.exp(eps)+15').replace('math.exp(eps)+9','math.exp(eps)+15').replace('1-10*q','1-16*q')
source=source.replace('np.minimum(3,np.searchsorted','np.minimum(6,np.searchsorted')
source=source.replace('for j in range(4)','for j in range(7)')
source=source.replace('np.full((5,5),2*q)','np.full((8,5),2*q)').replace('out[4,0]+=lam;out[:4,1:]','out[7,0]+=lam;out[:7,1:]').replace('5,2).sum','8,2).sum')
module=types.ModuleType('fine_channel_implementation');module.__file__=str(B/'fine_channel.py')
exec(compile(source,str(B/'fine_channel.py'),'exec'),module.__dict__)
adaptive_fit=module.adaptive_fit;fit=module.fit;law=module.law;clock_estimate=module.clock_estimate

def encode(records,mu,d,R,cfg,seed):
 from mechanism import ATOMS,GRID,IP,QU
 C,T,N=records['A'].shape;ng=np.array([int(.6*N),N-int(.6*N)]);m0=(d['lo']+d['hi'])/2;Bv=(d['hi']-d['lo'])/2
 centers=np.stack([mu@IP.T,np.broadcast_to(m0[:,None,None],(C,T,len(QU)))],axis=2)
 rad=np.stack([R,np.broadcast_to(Bv[:,None],(C,T))],axis=2);counts=np.zeros((C,T,2,16),dtype=int)
 rng=np.random.default_rng(seed+321);lam=(np.exp(cfg['eps'])-1)/(np.exp(cfg['eps'])+15)
 for c in range(C):
  for t in range(T):
   perm=rng.permutation(N);cursor=0
   for g in range(2):
    ix=perm[cursor:cursor+ng[g]];cursor+=ng[g];u=records['u'][c,t,ix];active=records['A'][c,t,ix]
    key=np.where(active,np.minimum(6,np.searchsorted(ATOMS,u,side='right')-1),7)
    center=np.interp(u,GRID,mu[c,t]) if g==0 else m0[c];r=np.clip((records['y'][c,t,ix]-center)/rad[c,t,g],-1,1);r=np.where(active,r,0)
    latent=2*key+np.where(rng.random(len(ix))<(1+r)/2,0,1);z=np.where(rng.random(len(ix))<lam,latent,rng.integers(0,16,len(ix)))
    if cfg['alpha']:z[records['bad'][c,ix]]=12
    counts[c,t,g]=np.bincount(z,minlength=16)
 return counts,rad,centers,ng,[0,0]

def pckv_estimate(counts,epsilon):
 n=counts.sum(-1,keepdims=True);q=1/(np.exp(epsilon)+15);lam=1-16*q;pair=counts.reshape(*counts.shape[:-1],8,2)
 f=np.clip((pair.sum(-1)-2*n*q)/(n*lam),1/n,1);nn=np.clip((pair-n[...,None]*q)/lam,0,n[...,None]*f[...,None])
 return (nn[...,0]-nn[...,1])/(n*f)
