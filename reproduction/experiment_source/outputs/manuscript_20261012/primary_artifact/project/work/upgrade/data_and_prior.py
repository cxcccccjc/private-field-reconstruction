from common import *
from author_models import MAMBA
from torch import nn
import json,time

class TimePrior(nn.Module):
 def __init__(self,C):
  super().__init__();self.C=C;self.proj=nn.Linear(C*8+4,16)
  self.block=MAMBA.Mamba(16,d_state=16,expand=2,use_fast_path=False)
  self.head=nn.Sequential(nn.Linear(16,64),nn.ELU(),nn.Linear(64,C*8))
 def forward(self,fields,cal,dt):
  x=self.proj(torch.cat([fields.flatten(2),cal],dim=-1))
  return self.head(self.block(x,dt)).reshape(*fields.shape)

def scene_data(name,C=None):
 d=np.load(P/'data'/f'{name}_canonical.npz',allow_pickle=False)
 y=d['values'].astype(float);cal=d['calendar'].astype(float);ts=d['time_unix_s']
 if name=='beijing':y=y[:,:4 if C is None else C]
 # Entire chronological series; only window availability selects samples.
 cadence=max(1.,float(np.median(np.diff(ts))))
 nw=len(y)//8;y=y[:nw*8].reshape(nw,8,-1).transpose(0,2,1)
 cal=cal[:nw*8].reshape(nw,8,4).mean(axis=1);tw=ts[:nw*8].reshape(nw,8);ts=tw[:,0]
 duration=(tw[:,-1]-tw[:,0])/cadence
 good=np.all(np.isfinite(y),axis=(1,2)) & np.all((np.diff(tw,axis=1)>0)&(np.diff(tw,axis=1)<=2*cadence),axis=1)
 y=y[good];cal=cal[good];ts=ts[good];duration=duration[good]
 # Fixed-size development segments spread across chronology, not value strata.
 if len(y)>1600:
  indices=np.unique(np.linspace(0,len(y)-1,1600,dtype=int));y=y[indices];cal=cal[indices];ts=ts[indices];duration=duration[indices]
 te=int(.6*len(y));ve=int(.8*len(y));mean=y[:te].mean(axis=(0,2));std=np.maximum(y[:te].std(axis=(0,2)),1e-3)
 lo,hi={'beijing':(0.,1000.),'metro':(0.,10000.),'occupancy':(0.,10000.)}[name]
 yy=(y-mean[None,:,None])/std[None,:,None]
 dt=np.r_[1,np.diff(ts)/max(1,np.median(np.diff(ts)))];dt=np.log1p(np.maximum(dt,0))
 return dict(name=name,y=yy,cal=cal,dt=dt,ts=ts,te=te,ve=ve,mean=mean,std=std,cadence=cadence,duration=duration,
   lo=(lo-mean)/std,hi=(hi-mean)/std,hash=sha(P/'data'/f'{name}_canonical.npz'))

def train(d,seed=11,steps=500):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);C=d['y'].shape[1];net=TimePrior(C)
 opt=torch.optim.Adam(net.parameters(),lr=.002);ys=torch.tensor(d['y'],dtype=torch.float32);cs=torch.tensor(d['cal'],dtype=torch.float32)
 history=[];L=8
 for _ in range(steps):
  starts=rng.integers(L,d['te']-1,size=24);ix=starts[:,None]+np.arange(-L,0)[None,:]
  inp=ys[ix];out=net(inp,cs[ix+1],torch.tensor(d['dt'][ix+1],dtype=torch.float32))
  loss=(out-ys[ix+1]).square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();history.append(float(loss.detach()))
 net.eval();err=[]
 with torch.no_grad():
  for e in range(d['te'],d['ve'],max(1,(d['ve']-d['te'])//40)):
   ix=np.arange(e-L,e);out=net(ys[ix][None],cs[ix+1][None],torch.tensor(d['dt'][ix+1][None],dtype=torch.float32))[0,-1].numpy()
   err.append(out-d['y'][e])
 err=np.array(err)
 # Match the actual deployment rollout, rather than an overconfident one-step
 # teacher-forced variance after several autoregressive public forecasts.
 roll=[]
 for s in np.unique(np.linspace(d['te']+1,d['ve']-9,25,dtype=int)):
  tr,mm=episode(d,net,int(s),8);roll.append(mm-tr)
 rr=np.array(roll);R=np.maximum(.15,np.quantile(abs(rr),.90,axis=(0,3)));pv=np.maximum(.03,np.mean(rr**2,axis=(0,3)))
 return net,R,pv,dict(seed=seed,steps=steps,loss=history,R=R.tolist(),prior_variance=pv.tolist(),
   validation_rmse=float(np.sqrt(np.mean(err**2))),rollout_validation_rmse=float(np.sqrt(np.mean(rr**2))),
   uncertainty_calibration='public validation 8-step autoregressive episodes; per-site per-horizon')

def episode(d,net,start,length=8):
 hist=d['y'][start-8:start].copy();mus=[]
 with torch.no_grad():
  for t in range(length):
   e=start+t;ix=np.arange(e-8,e)
   out=net(torch.tensor(hist[-8:][None],dtype=torch.float32),torch.tensor(d['cal'][ix+1][None],dtype=torch.float32),torch.tensor(d['dt'][ix+1][None],dtype=torch.float32))[0,-1].numpy()
   out=np.clip(out,d['lo'][:,None],d['hi'][:,None]);mus.append(out);hist=np.concatenate([hist,out[None]],axis=0)
 return d['y'][start:start+length].transpose(1,0,2),np.array(mus).transpose(1,0,2)
