from common import *
from experiment_io import *
from data_and_prior import scene_data,train,episode
from protocol import draw_records,encode,oscar_input
from mechanism import adaptive_fit,CUTS,GRID
from paper_baselines import train_neural,oscar
import argparse,time,json

def oscar_with_prior(records,d,mu,R,world,config,seed):
 # Original OSCAR pipeline, with a public residual-domain input adapter.
 # This variant is identified separately from the authors' original input.
 C,T,N=records['A'].shape;pred=[];details=[]
 for c in range(C):
  key=np.minimum(3,np.searchsorted(CUTS[0],records['u'][c],side='right')-1)
  mids=(CUTS[0][:-1]+CUTS[0][1:])/2
  center=np.array([np.interp(mids,GRID,mu[c,t]) for t in range(T)])
  rad=np.maximum(R[c,:T],.15);presence=np.zeros((N,T,4),dtype=int);value=np.zeros((N,T,4))
  for t in range(T):
   ix=np.flatnonzero(records['A'][c,t]);kk=key[t,ix];presence[ix,t,kk]=1
   value[ix,t,kk]=np.clip((records['y'][c,t,ix]-center[t,kk]+rad[t])/(2*rad[t]),0,1)
  zz,de=oscar(value,presence,world['eps'],seed=seed,attack=records['bad'][c],**config)
  tr=center+rad[:,None]*(2*zz-1);node=np.minimum(3,np.searchsorted(CUTS[0],GRID,side='right')-1)
  pred.append(tr[:,node]);details.append(de)
 return np.array(pred),dict(per_site=details,adapter='public bin-center residual + publicly calibrated radius; original OSCAR stages retained')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--tag',default='confirmatory_v2');args=ap.parse_args();scene=args.scene
 chosen=json.loads((B/'results'/('tuning_time_corrected_'+scene)/'chosen.json').read_text())
 grid=[dict(N=2048,eps=4.,rho=.6,alpha=0.,attack='positive'),dict(N=512,eps=4.,rho=.6,alpha=0.,attack='positive'),
       dict(N=4096,eps=4.,rho=.6,alpha=0.,attack='positive'),dict(N=2048,eps=1.,rho=.6,alpha=0.,attack='positive'),
       dict(N=2048,eps=4.,rho=.2,alpha=0.,attack='positive'),dict(N=2048,eps=4.,rho=.6,alpha=.05,attack='positive')]
 methods=['our','OSCAR','TIME-DMF','TTDI','TIME-DMF+views','TTDI+views','OSCAR+public-prior']
 cfg=dict(scene=scene,seeds=[101,211,307],grid=grid,methods=methods,neural_configs=chosen,prior_steps=450,
  our_config={'steps':160,'maxrank':7,'dual_base':True,'clock_cut':True},
  split='three metadata-selected untouched test episodes; exclusion margin 24 windows around old first/middle/last development episodes',
  comparison='paper-named pipelines; uniform common functional-observation adapter for TIME-DMF/TTDI; +views substitutions use identical reports as our',
  privacy='one worker/site/window complete-event epsilon-LDP; eight-window episode sums to 8epsilon; public invites and history',
  field='real fixed reference fields, simulated heterogeneous continuous-time worker events; no real mobile roster claim')
 out,hashes=begin_run(args.tag+'_'+scene,cfg);starttime=time.time();d=scene_data(scene);starts=fresh_starts(d);rows=[]
 save_json(out/'split.json',dict(starts=starts,timestamps=[d['ts'][s:s+8] for s in starts],dataset_sha256=d['hash'],
  excluded_development_starts=np.unique(np.linspace(d['ve']+10,len(d['y'])-9,3,dtype=int)),split_points=[d['te'],d['ve']],size=len(d['y'])))
 for seed in cfg['seeds']:
  net,R,pvar,info=train(d,seed,450);torch.save(net.state_dict(),out/f'prior_{seed}.pt');save_json(out/f'prior_{seed}.json',info)
  for block,s in enumerate(starts):
   truth,mu=episode(d,net,s,8);qt=query_times(d,s)
   for w,world in enumerate(grid):
    records=draw_records(truth,mu,d,world,seed+block*23+w*101)
    cs,rad,centers,ng,views,_=encode(records,mu,d,R,world,seed+block*41+w*301,True)
    cu,ru,ceu,nu,vu,_=encode(records,mu,d,R,world,seed+block*41+w*301,False)
    label=f'{scene}_{seed}_{block}_{w}'
    np.savez_compressed(out/f'packet_{label}.npz',counts_multi=cs,counts_uniform=cu,rad=rad,centers=centers,ng=ng,rad_uniform=ru,centers_uniform=ceu,ng_uniform=nu,mu=mu,R=R,pvar=pvar,truth=truth,query_times=qt)
    predictions={};diags={}
    for method in methods:
     st=time.time()
     if method=='our':pred,diag=adaptive_fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,world['alpha'],seed=seed,**cfg['our_config'])
     elif method.startswith('TIME-DMF') or method.startswith('TTDI'):
      use=method.endswith('+views');pack=(cs,rad,centers,views) if use else (cu,ru,ceu,vu)
      name=method.split('+')[0];pred,diag=train_neural(name,pack[0],mu,pack[1],pack[2],world['eps'],pack[3],seed=seed,times=qt,**chosen[name])
     elif method=='OSCAR':
      vv,pp=oscar_input(records,d);pr=[];de=[]
      for c in range(truth.shape[0]):
       z,zz=oscar(vv[c],pp[c],world['eps'],seed=seed,attack=records['bad'][c],**chosen['OSCAR'])
       node=np.minimum(3,np.searchsorted(CUTS[0],GRID,side='right')-1)
       pr.append(d['lo'][c]+(d['hi'][c]-d['lo'][c])*z[:,node]);de.append(zz)
      pred=np.array(pr);diag={'per_site':de}
     elif method=='OSCAR+public-prior':pred,diag=oscar_with_prior(records,d,mu,R,world,chosen['OSCAR'],seed)
     pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth;physical=err*d['std'][:,None,None]
     rows.append(dict(scene=scene,seed=seed,block=block,start=s,world=w,method=method,**world,
      rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),physical_rmse=float(np.sqrt(np.mean(physical**2))),seconds=time.time()-st,targets=err.size))
     predictions[method]=pred;diags[method]=diag;print('RESULT',label,method,round(rows[-1]['rmse'],4),round(rows[-1]['seconds'],2),flush=True)
    np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,mu=mu,**predictions);save_json(out/f'diagnostic_{label}.json',diags);write_rows(out/'metrics.csv',rows)
 end_run(out,hashes,rows,starttime)

if __name__=='__main__':main()
