from common import *
from mechanism import *
import hashlib

def draw_records(truth,mu,d,cfg,seed):
 C,T,Q=truth.shape;N=cfg['N'];rng=np.random.default_rng(seed)
 rho_i=np.clip(cfg['rho']*(.6+.8*rng.random((C,N))),.01,.98)
 a=np.array([.1,.2,.3,.4])[None,None,:]*np.exp(.4*rng.normal(size=(C,N,1))*np.array([-1.5,-.5,.5,1.5])[None,None,:]);a/=a.sum(axis=-1,keepdims=True)
 A=rng.random((C,T,N))<rho_i[:,None,:];u=np.empty((C,T,N));y=np.empty_like(u)
 for c in range(C):
  component=(rng.random((T,N,1))>np.cumsum(a[c],axis=-1)[None,:,:]).sum(axis=-1)
  u[c]=rng.beta(component+1,4-component)
  for t in range(T):y[c,t]=np.interp(u[c,t],GRID,truth[c,t])
 sigma=cfg.get('sensor_sigma',0.)
 if sigma:
  margin=np.minimum(y-d['lo'][:,None,None],d['hi'][:,None,None]-y)
  noise=np.clip(rng.normal(0,sigma,y.shape),-np.maximum(margin,0),np.maximum(margin,0));y+=noise
 bad=np.zeros((C,N),dtype=bool)
 for c in range(C):bad[c,rng.choice(N,int(N*cfg['alpha']),replace=False)]=True
 return dict(A=A,u=u,y=y,bad=bad,a=a,rho_i=rho_i)

def encode(records,mu,d,R,cfg,seed,multi=True):
 C,T,N=records['A'].shape;G=4 if multi else 2;views=[0,0,1,1] if multi else [0,0]
 proportions=[.3,.2,.3,.2] if multi else [.6,.4];ng=np.array([int(N*x) for x in proportions]);ng[-1]=N-ng[:-1].sum()
 m0=(d['lo']+d['hi'])/2;Bv=(d['hi']-d['lo'])/2
 centers=np.stack([mu@IP.T if g%2==0 else np.broadcast_to(m0[:,None,None],(C,T,len(QU))) for g in range(G)],axis=2)
 if np.ndim(R)==1:rr=np.broadcast_to(R[:,None],(C,T))
 else:rr=R[:,:T]
 rad=np.stack([rr if g%2==0 else np.broadcast_to(Bv[:,None],(C,T)) for g in range(G)],axis=2)
 counts=np.zeros((C,T,G,10),dtype=int);ids=[];worker_z=np.empty((C,T,N),dtype=int);worker_g=np.empty_like(worker_z)
 lam=(np.exp(cfg['eps'])-1)/(np.exp(cfg['eps'])+9);rng=np.random.default_rng(seed+321)
 for c in range(C):
  for t in range(T):
   perm=rng.permutation(N);cursor=0
   for g in range(G):
    ix=perm[cursor:cursor+ng[g]];cursor+=ng[g];v=views[g];uu=records['u'][c,t,ix];active=records['A'][c,t,ix]
    key=np.minimum(3,np.searchsorted(CUTS[v],uu,side='right')-1);key=np.where(active,key,4)
    center=np.interp(uu,GRID,mu[c,t]) if g%2==0 else m0[c]
    r=np.clip((records['y'][c,t,ix]-center)/rad[c,t,g],-1,1);r=np.where(active,r,0)
    sign=np.where(rng.random(len(ix))<(1+r)/2,0,1);latent=2*key+sign
    z=np.where(rng.random(len(ix))<lam,latent,rng.integers(0,10,len(ix)))
    if cfg['alpha']:
     bi=records['bad'][c,ix]
     if cfg.get('attack','positive')=='positive':z[bi]=6
     else:z[bi]=np.where(g%2==0,0,6)
    counts[c,t,g]=np.bincount(z,minlength=10);worker_z[c,t,ix]=z;worker_g[c,t,ix]=g
 return counts,rad,centers,ng,views,dict(z=worker_z,g=worker_g)

def oscar_input(records,d):
 C,T,N=records['A'].shape;allv=[];alli=[]
 for c in range(C):
  key=np.minimum(3,np.searchsorted(CUTS[0],records['u'][c],side='right')-1)
  presence=np.zeros((N,T,4),dtype=int);value=np.zeros((N,T,4))
  m0=d['lo'][c];bb=d['hi'][c]-d['lo'][c]
  for t in range(T):
   ii=np.flatnonzero(records['A'][c,t]);kk=key[t,ii];presence[ii,t,kk]=1;value[ii,t,kk]=(records['y'][c,t,ii]-m0)/bb
  allv.append(value);alli.append(presence)
 return allv,alli
