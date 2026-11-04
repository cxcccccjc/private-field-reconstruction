from common import *
from experiment_io import *
from data_and_prior import scene_data
from protocol import draw_records
from paper_baselines import oscar
from mechanism import ATOMS,GRID,CUTS
import fine_channel
import argparse,time,json

def packet(path):
 ready=path.with_name(path.name.replace('packet_','diagnostic_').replace('.npz','.json'));start=time.time()
 while not ready.exists():
  if time.time()-start>7200:raise TimeoutError(str(ready))
  time.sleep(.5)
 return np.load(path)

def oscar_context(records,d,mu,R,world,configuration,K=4,seed=101):
 C,T,N=records['A'].shape;cuts=CUTS[0] if K==4 else np.r_[0,(GRID[:-1]+GRID[1:])/2,1];representatives=(cuts[:-1]+cuts[1:])/2 if K==4 else GRID
 pred=[];details=[]
 for c in range(C):
  key=np.minimum(K-1,np.searchsorted(cuts,records['u'][c],side='right')-1);presence=np.zeros((N,T,K),dtype=int)
  # Strong padding: a public neutral residual in every missing coordinate.
  # Only one coordinate can differ from 1/2, so complete-event l1 sensitivity=1.
  values=np.full((N,T,K),.5);center=np.array([np.interp(representatives,GRID,mu[c,t]) for t in range(T)])
  for t in range(T):
   ix=np.flatnonzero(records['A'][c,t]);kk=key[t,ix];presence[ix,t,kk]=1
   values[ix,t,kk]=np.clip((records['y'][c,t,ix]-center[t,kk]+R[c,t])/(2*R[c,t]),0,1)
  z,de=oscar(values,presence,world['eps'],seed=seed,attack=records['bad'][c],value_sensitivity=1.,**configuration)
  field=center+R[c,:,None]*(2*z-1)
  pred.append(field if K==8 else field[:,np.minimum(3,np.searchsorted(cuts,GRID,side='right')-1)]);details.append(de)
 return np.array(pred),details

def encode_all(records,mu,d,R,world,seed,innovation):
 C,T,N=records['A'].shape;counts=np.zeros((C,T,1,16),dtype=int);rng=np.random.default_rng(seed+809)
 lam=(np.exp(world['eps'])-1)/(np.exp(world['eps'])+15);m0=(d['lo']+d['hi'])/2;B=(d['hi']-d['lo'])/2
 for c in range(C):
  for t in range(T):
   u=records['u'][c,t];active=records['A'][c,t];key=np.where(active,np.minimum(6,np.searchsorted(ATOMS,u,side='right')-1),7)
   center=np.interp(u,GRID,mu[c,t]) if innovation else m0[c];radius=R[c,t] if innovation else B[c]
   r=np.clip((records['y'][c,t]-center)/radius,-1,1);r=np.where(active,r,0)
   latent=2*key+np.where(rng.random(N)<(1+r)/2,0,1);z=np.where(rng.random(N)<lam,latent,rng.integers(0,16,N))
   if world['alpha']:z[records['bad'][c]]=12
   counts[c,t,0]=np.bincount(z,minlength=16)
 return counts

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);args=ap.parse_args();scene=args.scene
 cfg=dict(scene=scene,seeds=[101,211,307],blocks=[0,1,2],worlds=list(range(6)),
  purpose='Stronger paper baselines: PCKV-GRR seven cells still4bits; original stages/correction use every worker; neutral public-context OSCAR padding with sensitivity1; finer8cell grid.',
  our16='same adaptive field decoder/priors/solver, replace only the channel and public cohorts')
 out,hashes=begin_run('grid_v4_'+scene,cfg);started=time.time();rows=[];d=scene_data(scene);src=B/'results'/('confirmatory_v4_'+scene)
 worlds=json.loads((src/'lock.json').read_text())['grid'];configs=json.loads((src/'lock.json').read_text())['neural_configs']
 for seed in cfg['seeds']:
  for block in range(3):
   for w in range(6):
    label=f'{scene}_{seed}_{block}_{w}';p=packet(src/f'packet_{label}.npz');mu=p['mu'];truth=p['truth'];world=worlds[w];R=p['R'];pv=p['pvar']
    rec=draw_records(truth,mu,d,world,seed+block*23+w*101);co,ra,ce,ng,views=fine_channel.encode(rec,mu,d,R,world,seed+block*41+w*301)
    raw_counts=encode_all(rec,mu,d,R,world,seed+block*41+w*301,False);context_counts=encode_all(rec,mu,d,R,world,seed+block*41+w*301,True)
    raw_means=fine_channel.pckv_estimate(raw_counts,world['eps']);context_means=fine_channel.pckv_estimate(context_counts,world['eps']);node=np.minimum(6,np.searchsorted(ATOMS,GRID,side='right')-1)
    raw=ce[:,:,1,0,None]+ra[:,:,1,None]*raw_means[:,:,0,:7][:,:,node]
    context=mu+ra[:,:,0,None]*context_means[:,:,0,:7][:,:,node]
    predictions={};diags={}
    for method in ['PCKV-GRR (7 cells)','PCKV-GRR+public-prior (7 cells)','OSCAR+public-context (4 cells)','OSCAR+public-context (8 cells)','our (16 symbols)']:
     st=time.time()
     if method=='PCKV-GRR (7 cells)':pred=raw;dd={}
     elif method=='PCKV-GRR+public-prior (7 cells)':pred=context;dd={}
     elif method.startswith('OSCAR'):
      pred,dd=oscar_context(rec,d,mu,R,world,configs[str(world['eps'])]['OSCAR'],8 if '8 cells' in method else 4,seed)
     else:pred,dd=fine_channel.adaptive_fit(co,mu,ra,ce,ng,pv,world['eps'],views,world['alpha'],steps=160,maxrank=7,seed=seed)
     pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
     rows.append(dict(scene=scene,seed=seed,block=block,world=w,method=method,**world,rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),physical_rmse=float(np.sqrt(np.mean((err*d['std'][:,None,None])**2))),seconds=time.time()-st))
     predictions[method]=pred;diags[method]=dd;print('GRID',label,method,round(rows[-1]['rmse'],4),flush=True)
    np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,counts16=co,**predictions);save_json(out/f'diagnostic_{label}.json',diags);write_rows(out/'metrics.csv',rows)
 end_run(out,hashes,rows,started)

if __name__=='__main__':main()
