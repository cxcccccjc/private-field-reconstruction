from common import *
import json,csv,time,argparse
from data_and_prior import scene_data,train,episode
from protocol import draw_records,encode,oscar_input
from mechanism import fit,adaptive_fit,CUTS,GRID
from paper_baselines import train_neural,oscar,nano

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--tag',default='development');ap.add_argument('--scenes',default='beijing,metro,occupancy');ap.add_argument('--seeds',default='11,23,37');ap.add_argument('--quick',action='store_true');ap.add_argument('--methods',default='our,OSCAR,TIME-DMF,TTDI');ap.add_argument('--prior-steps',type=int,default=450);ap.add_argument('--nn-epochs',type=int,default=400);args=ap.parse_args()
 out=B/'results'/args.tag;out.mkdir(parents=True,exist_ok=True)
 grid=[dict(N=2048,eps=4.,rho=.6,alpha=0.,attack='positive'),dict(N=512,eps=4.,rho=.6,alpha=0.,attack='positive'),
       dict(N=4096,eps=4.,rho=.6,alpha=0.,attack='positive'),dict(N=2048,eps=1.,rho=.6,alpha=0.,attack='positive'),
       dict(N=2048,eps=4.,rho=.2,alpha=0.,attack='positive'),dict(N=2048,eps=4.,rho=.6,alpha=.05,attack='positive')]
 if args.quick:grid=grid[:1]
 methods=args.methods.split(',');cfg=dict(grid=grid,methods=methods,seeds=[int(x) for x in args.seeds.split(',')],scenes=args.scenes.split(','),
  scenarios='Real fixed reference fields + simulated continuous-time worker events; no native crowd identity claim',
  point_our='interleaved cohort partitions, privacy-report order selection, global contamination profile, public time-aware neural prior',
  baselines='OSCAR full paper route; TIME-DMF/TTDI pinned author architecture and original loss family with common functional-observation adapter',
  privacy_unit='one worker/site/window event; sum across 8 windows; known public invitations/covers',
  nn_epochs=args.nn_epochs,prior_steps=args.prior_steps,query_nodes=GRID.tolist(),locked_before_running=True)
 (out/'lock.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8');starttime=time.time();rows=[];all_diags=[]
 for scene in cfg['scenes']:
  d=scene_data(scene)
  starts=np.unique(np.linspace(d['ve']+10,len(d['y'])-9,1 if args.quick else 3,dtype=int))
  for seed in cfg['seeds']:
   net,R,pvar,traininfo=train(d,seed,args.prior_steps)
   torch.save(net.state_dict(),out/f'prior_{scene}_{seed}.pt');(out/f'prior_{scene}_{seed}.json').write_text(json.dumps(traininfo),encoding='utf-8')
   print('PRIOR',scene,seed,traininfo['validation_rmse'],flush=True)
   for block,s in enumerate(starts):
    truth,mu=episode(d,net,int(s),8);times=(d['ts'][s:s+8]-d['ts'][s])/max(1,np.median(np.diff(d['ts'])))
    for w,world in enumerate(grid):
     cfg0={**world,'sensor_sigma':0.};records=draw_records(truth,mu,d,cfg0,seed+block*23+w*101)
     cs,rad,centers,ng,views,_=encode(records,mu,d,R,cfg0,seed+block*41+w*301,True)
     cu,ru,ceu,nu,vu,_=encode(records,mu,d,R,cfg0,seed+block*41+w*301,False)
     label=f'{scene}_{seed}_{block}_{w}'
     np.savez_compressed(out/f'packet_{label}.npz',counts_multi=cs,counts_uniform=cu,mu=mu,R=R,truth=truth,ng=ng)
     predictions={};diag={}
     for method in methods:
      st=time.time()
      if method=='our':pred,dd=adaptive_fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,world['alpha'],steps=45 if args.quick else 65,seed=seed)
      elif method=='our-fixed1':pred,dd=fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,1,world['alpha'],steps=65)
      elif method=='our-fixed4':pred,dd=fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,4,world['alpha'],steps=65)
      elif method=='our-fixed7':pred,dd=fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,7,world['alpha'],steps=65)
      elif method=='our-uniform':pred,dd=adaptive_fit(cu,mu,ru,ceu,nu,pvar,world['eps'],vu,world['alpha'],steps=65,seed=seed,maxrank=4)
      elif method=='our-independent-cap':pred,dd=fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,4,world['alpha'],steps=65,profile='independent')
      elif method=='our-no-robust':pred,dd=adaptive_fit(cs,mu,rad,centers,ng,pvar,world['eps'],views,0.,steps=65,seed=seed)
      elif method in ['TIME-DMF','TTDI','TIME-DMF+views','TTDI+views']:
       use=method.endswith('+views');pack=(cs,rad,centers,views) if use else (cu,ru,ceu,vu)
       name=method.split('+')[0];pred,dd=train_neural(name,pack[0],mu,pack[1],pack[2],world['eps'],pack[3],epochs=args.nn_epochs,seed=seed,times=times)
      elif method=='OSCAR':
       val,part=oscar_input(records,d);pp=[];details=[]
       for c in range(truth.shape[0]):
        tr,de=oscar(val[c],part[c],world['eps'],seed=seed,rank=8,epochs=160,attack=records['bad'][c]);m0=d['lo'][c];bb=d['hi'][c]-d['lo'][c]
        node=np.minimum(3,np.searchsorted(CUTS[0],GRID,side='right')-1);pp.append(m0+bb*tr[:,node]);details.append(de)
       pred=np.array(pp);dd={'per_site':details}
      elif method=='NANO':
       val,part=oscar_input(records,d);pp=[];details=[]
       for c in range(truth.shape[0]):
        tr,de=nano(val[c],part[c],world['eps']*8,seed=seed);m0=d['lo'][c];bb=d['hi'][c]-d['lo'][c]
        node=np.minimum(3,np.searchsorted(CUTS[0],GRID,side='right')-1);pp.append(m0+bb*tr[:,node]);details.append(de)
       pred=np.array(pp);dd={'per_site':details,'scope':'native value-private/public participation/time, separate privacy scope; not included in full-event ranking'}
      elif method=='prior-only':pred=mu.copy();dd={}
      else:raise ValueError(method)
      pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth;physical=err*d['std'][:,None,None]
      rows.append(dict(scene=scene,seed=seed,block=block,world=w,method=method,**world,rmse=float(np.sqrt(np.mean(err**2))),
       mae=float(np.mean(abs(err))),physical_rmse=float(np.sqrt(np.mean(physical**2))),seconds=time.time()-st,targets=err.size))
      predictions[method]=pred;diag[method]=dd
      print('RESULT',label,method,round(rows[-1]['rmse'],4),round(rows[-1]['seconds'],2),flush=True)
     np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,mu=mu,**predictions)
     def serial(obj):
      if isinstance(obj,np.ndarray):return obj.tolist()
      if isinstance(obj,np.generic):return obj.item()
      raise TypeError(type(obj).__name__)
     (out/f'diagnostic_{label}.json').write_text(json.dumps(diag,default=serial),encoding='utf-8')
     with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
      wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 (out/'run.json').write_text(json.dumps({'wall_seconds':time.time()-starttime,'rows':len(rows),'script_sha256':sha(__file__),'baseline_code_sha256':sha(B/'paper_baselines.py'),'old_report_sha256':sha(B.parents[1]/'outputs/proposal_report.html')},indent=2),encoding='utf-8')

if __name__=='__main__':main()
