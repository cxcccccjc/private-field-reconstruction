from common import *
from experiment_io import *
from data_and_prior import scene_data
from protocol import draw_records,encode
from mechanism import *
from paper_baselines import train_neural
import time,json

def adaptive_codes(counts,mu,rad,centers,ng,eps,views):
 clock=clock_estimate(counts,eps,views);C,T=mu.shape[:2];codes=np.zeros((C,T,4),dtype=int)
 for c in range(C):
  for t in range(T):
   coeff=torch.zeros(7,dtype=torch.float64,requires_grad=True)
   base=torch.tensor(mu[c:c+1,t:t+1]@IP.T);rr=torch.tensor(rad[c:c+1,t:t+1]);cc=torch.tensor(centers[c:c+1,t:t+1]);ww=torch.tensor(clock[c:c+1,t:t+1,:,1:])
   def fn(z):return law(base+(torch.tensor(NODAL_Q[:,:7])@z)[None,None],None,rr,cc,ww,eps,views)[0,0]
   prob=fn(coeff).detach().numpy();jac=torch.autograd.functional.jacobian(fn,coeff).numpy()
   fisher=np.einsum('g,gjk,gjl,gj->kl',ng,jac,jac,1/np.maximum(prob,1e-9))+.01*np.eye(7)
   influence=np.einsum('k,gjk,gj->gj',np.linalg.solve(fisher,NODAL_GRID[4,:7]),jac,1/np.maximum(prob,1e-9))
   codes[c,t]=influence.argmax(axis=-1)
 return codes

def forge(counts,worker,bad,codes):
 out=counts.copy();C,T=out.shape[:2]
 for c in range(C):
  for t in range(T):
   for g in range(out.shape[2]):
    ix=bad[c]&(worker['g'][c,t]==g);out[c,t,g]-=np.bincount(worker['z'][c,t,ix],minlength=10);out[c,t,g,codes[c,t,g]]+=ix.sum()
 assert out.min()>=0 and np.array_equal(out.sum(-1),counts.sum(-1))
 return out

def main():
 settings=['sensor-noise','time-skew','negative','null-clock','adaptive-target','mimic-shift']
 out,hashes=begin_run('stress_v3',{'scenes':['beijing','metro','occupancy'],'seed':101,'blocks':[0,1,2],'settings':settings,
  'attacker':'fixed5% identities before grouping; legal-code arbitrary forgeries, including an influence attack observing honest private reports; no raw honest records used by decoder',
  'purpose':'Separate sensor/model misspecification from adversarial payload; same private packet for our and both named neural replacements; source OSCAR is already in full main comparison'});started=time.time();rows=[]
 for scene in ['beijing','metro','occupancy']:
  d=scene_data(scene);src=B/'results'/('confirmatory_v3_'+scene);conf=json.loads((src/'lock.json').read_text())['neural_configs']
  for block in range(3):
   packet=np.load(src/f'packet_{scene}_101_{block}_0.npz');mu=packet['mu'];truth=packet['truth'];R=packet['R'];pv=packet['pvar'];qt=packet['query_times']
   for setting in settings:
    attack=setting not in ['sensor-noise','time-skew'];world=dict(N=2048,eps=4.,rho=.6,alpha=.05 if attack else 0.,sensor_sigma=.1 if setting=='sensor-noise' else 0.)
    rec=draw_records(truth,mu,d,world,5001+block)
    if setting=='time-skew':
     rng=np.random.default_rng(6101+block);rec['u']=rng.beta(15,3,rec['u'].shape)
     for c in range(truth.shape[0]):
      for t in range(8):rec['y'][c,t]=np.interp(rec['u'][c,t],GRID,truth[c,t])
    if setting=='mimic-shift':rec['y']=np.clip(rec['y']+rec['bad'][:,None,:]*1.,d['lo'][:,None,None],d['hi'][:,None,None])
    counts,rad,centers,ng,views,worker=encode(rec,mu,d,R,{**world,'alpha':0.},7101+block,True)
    if setting in ['negative','null-clock','adaptive-target']:
     code=adaptive_codes(counts,mu,rad,centers,ng,4.,views) if setting=='adaptive-target' else np.full(counts.shape[:-1],7 if setting=='negative' else 8)
     counts=forge(counts,worker,rec['bad'],code)
    label=f'{scene}_101_{block}_{setting}';preds={};diags={}
    for method in ['our','TIME-DMF+views','TTDI+views']:
     st=time.time()
     if method=='our':pred,de=adaptive_fit(counts,mu,rad,centers,ng,pv,4.,views,world['alpha'],steps=160,maxrank=7,seed=101)
     else:
      name=method.split('+')[0];pred,de=train_neural(name,counts,mu,rad,centers,4.,views,seed=101,times=qt,**conf[name])
     pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
     rows.append(dict(scene=scene,seed=101,block=block,setting=setting,method=method,rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),seconds=time.time()-st,alpha=world['alpha']))
     preds[method]=pred;diags[method]=de;print('STRESS',label,method,round(rows[-1]['rmse'],4),flush=True)
    np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,counts=counts,**preds);save_json(out/f'diagnostic_{label}.json',diags);write_rows(out/'metrics.csv',rows)
 end_run(out,hashes,rows,started)

if __name__=='__main__':main()
