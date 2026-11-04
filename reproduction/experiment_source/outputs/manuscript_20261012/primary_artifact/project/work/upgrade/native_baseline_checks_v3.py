from common import *
from author_models import timedmf,ttdi
from data_and_prior import scene_data
from paper_baselines import nano
from experiment_io import *
from torch import nn
import time

def ttdi_acquisition(truth,seed=19):
 # Eqs 6--12: known trusted workers, options, coverage/verification recruitment,
 # Bayesian verification counts, converged-worker utility, latest-history O.
 H,L=truth.shape;R=50;Y=3;options=10;rng=np.random.default_rng(seed)
 true_prob=np.clip(rng.normal(.5,.2,R),.05,.95);true_prob[:2]=1
 success=np.ones(R);total=np.full(R,2.);known={0,1};converged=set();identities=np.full((H,L),-1,dtype=int);data=np.zeros((H,L));ledger=[]
 target=int(np.ceil(.5*H));psi=.01;verify_limit=int(.3*H)
 for t in range(L):
  opt=np.array([[rng.choice(H,Y,replace=False) for _ in range(options)] for __ in range(R)])
  is_true=rng.random((R,options,Y))<true_prob[:,None,None]
  err=truth[opt,t]*rng.uniform(.1,.5,(R,options,Y))*rng.choice([-1,1],size=(R,options,Y))
  values=truth[opt,t]+np.where(is_true,0.,err)
  covered=set();gold=set();selected=[];used=set();verifications=0
  for r in sorted(known):
   k=min(range(options),key=lambda k:len(covered&set(opt[r,k])))
   selected.append((r,k));used.add(r);covered.update(opt[r,k]);gold.update(opt[r,k])
   if len(covered)>=target:break
  while len(covered)<target:
   pairs=[]
   for r in range(R):
    if r in used:continue
    trust=success[r]/total[r]
    for k in range(options):
     tasks=set(opt[r,k]);utility=trust*(Y-len(covered&tasks))
     if r not in converged and verifications<verify_limit:utility+=len(gold&tasks)
     pairs.append((utility,r,k))
   _,r,k=max(pairs);selected.append((r,k));used.add(r);covered.update(opt[r,k]);old=success[r]/total[r]
   for j,h in enumerate(opt[r,k]):
    if h in gold:
     # Native public verification observes the compared submitted reading.
     success[r]+=float(abs(values[r,k,j]-truth[h,t])<1e-10);total[r]+=1;verifications+=1
   if 0<abs(success[r]/total[r]-old)<=psi:converged.add(r)
   if success[r]/total[r]>=.95:known.add(r)
  for r,k in selected:
   for j,h in enumerate(opt[r,k]):
    oldid=identities[h,t]
    if oldid<0 or success[r]/total[r]>=success[oldid]/total[oldid]:identities[h,t]=r;data[h,t]=values[r,k,j]
  ledger.append(dict(slot=t,recruited=len(selected),coverage=len(covered),verifications=verifications,converged=len(converged)))
 trust=np.zeros_like(data)
 for r in range(R):trust[identities==r]=1. if r in known else success[r]/total[r]
 return data,trust,identities,ledger

def train_ttdi_native(data,trust,seed=19,epochs=1500,use_trust=True):
 torch.manual_seed(seed);H,L=data.shape;net,pt,ps=ttdi(H,L,dropout=.2)
 for p in net.parameters():
  if p.ndim>1:nn.init.xavier_uniform_(p)
 mask=data!=0;mean=data[mask].mean();std=max(data[mask].std(),.01);x=torch.tensor(np.where(mask,(data-mean)/std,0.).T,dtype=torch.float32)
 m=torch.tensor(mask.T,dtype=torch.float32);o=torch.tensor(trust.T if use_trust else np.ones_like(trust.T),dtype=torch.float32)
 opt=torch.optim.Adam(net.parameters(),lr=.0005);best=float('inf');state=None;history=[]
 for _ in range(epochs):
  y=net(x,pt,ps,1.).squeeze(0)
  # Author source applies trust weight to elementwise squared error.
  loss=(((y-x)*m).square()*o.pow(2)).sum()/(2*L)
  loss+=1e-3*.5*sum(p.square().sum() for p in net.parameters() if p.ndim>1)
  opt.zero_grad();loss.backward();opt.step();history.append(float(loss.detach()))
  if history[-1]<best:best=history[-1];state={k:v.detach().clone() for k,v in net.state_dict().items()}
 net.load_state_dict(state);net.eval()
 with torch.no_grad():pred=net(x,pt,ps,1.).squeeze(0).numpy().T*std+mean
 return pred,history

def query_generate(net,times,tquery,seed):
 torch.manual_seed(seed);at=int(np.searchsorted(times,tquery))
 z=net.z.detach().T;placeholder=torch.randn(1,z.shape[1]);zz=torch.cat([z[:at],placeholder,z[at:]],dim=0)
 tt=np.insert(times,at,tquery);dt=torch.tensor(np.log1p(np.r_[0,np.diff(tt)]),dtype=torch.float32)
 with torch.no_grad():return net.dmf(net.mamba(zz[None],dt)[0])[at].numpy()

def main():
 out,hashes=begin_run('native_checks_v3',{'scope':'public validation only; native task scope or non-private model sanity, not full-event ranking','TIME-DMF':'Algorithm1 frozen placeholder insertion, 5000 default epochs','TTDI':'Eqs6-13 end-to-end acquisition/trust and both attention branches'});start=time.time();rows=[];d=scene_data('beijing')
 s=int(d['te']+.4*(d['ve']-d['te']));truth=d['y'][s:s+8].transpose(1,2,0).reshape(32,8)
 data,o,ids,ledger=ttdi_acquisition(truth);save_json(out/'TTDI_acquisition.json',dict(ledger=ledger,trust_observed=o[data!=0],mask_density=float((data!=0).mean())))
 preds={}
 for enabled in [False,True]:
  pred,hist=train_ttdi_native(data,o,use_trust=enabled)
  err=pred[data==0]-truth[data==0];rows.append(dict(method='TTDI' if enabled else 'TTDI without TLF',scope='native publicly verified data',rmse=float(np.sqrt(np.mean(err**2))),targets=err.size))
  preds['TTDI' if enabled else 'TTDI_without_TLF']=pred;save_json(out/('TTDI_history_'+str(enabled)+'.json'),hist);print('NATIVE',rows[-1],flush=True)
 np.savez_compressed(out/'TTDI.npz',truth=truth,data=data,trust=o,ids=ids,**preds)
 # Native TIME-DMF fitting and Q-G off-grid queries on public validation.
 flat=d['y'][s:s+8].transpose(1,0,2).reshape(4,64);times=query_times(d,s).ravel();rng=np.random.default_rng(41)
 keep=np.sort(rng.choice(64,48,replace=False));query=np.setdiff1d(np.arange(64),keep)
 torch.manual_seed(41);net=timedmf(4,len(keep));dt=torch.tensor(np.log1p(np.r_[0,np.diff(times[keep])]),dtype=torch.float32)
 target=torch.tensor(flat[:,keep],dtype=torch.float32);mask=torch.tensor(rng.random(target.shape)>.4,dtype=torch.float32)
 opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.001);hist=[]
 for e in range(5000):
  pred=net(dt)[0];loss=((pred-target)*mask).square().mean();opt.zero_grad();loss.backward();opt.step();hist.append(float(loss.detach()))
 # Queries are absent from latent training; no gradient updates or true tau access.
 qpred=np.array([[query_generate(net,times[keep],times[q],1000+j) for q in query] for j in range(8)])
 qtruth=flat[:,query].T;qr=np.sqrt(((qpred-qtruth[None])**2).mean(axis=(1,2)))
 save_json(out/'TIME-DMF_QG.json',dict(query_index=query,query_rmse_by_placeholder_seed=qr,training_loss=hist,
  parameters_unchanged=True,observed_times=times[keep],query_times=times[query],scope='native public timestamps; does not grant raw private times in main comparison'))
 np.savez_compressed(out/'TIME-DMF_QG.npz',truth=qtruth,predictions=qpred)
 rows.append(dict(method='TIME-DMF Q-G',scope='public held-out query moments',rmse=float(qr.mean()),targets=qtruth.size));print('NATIVE',rows[-1],flush=True)
 # Literal printed distances can be negative or undefined: report, do not hide.
 l=np.logspace(-8,1,100);K=4;os=l+np.sqrt(K)*np.log(l);t=1-(np.sqrt(2*np.pi)/2)**K;b=2/np.sqrt(K)*(np.sqrt(2*np.pi)/2)**K
 nc=t*l*l-b*l+2*np.log(l)
 save_json(out/'printed_formula_diagnostics.json',dict(OSCAR_negative_distance_count=int((os<0).sum()),NANO_negative_distance_count=int((nc<0).sum()),NANO_quadratic_coefficient=float(t),zero_residual_log_defined=False,
  interpretation='Raw all-log distances cannot guarantee positive worker costs; main uses explicit bounded numerical interpretation, checked against likelihood family.'))
 write_rows(out/'metrics.csv',rows);end_run(out,hashes,rows,start)

if __name__=='__main__':main()

