from common import *
from experiment_io import *
from data_and_prior import scene_data,train,episode
from protocol import draw_records,encode,oscar_input
from paper_baselines import train_neural,oscar
import argparse,time

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--time-only',action='store_true');args=ap.parse_args();scene=args.scene
 cfg=dict(scene=scene,seeds=[11],split='public chronological validation only',prior_steps=450,
  neural_grid=[{'base_mode':b,'output_reg':r,'epochs':e} for b in ['innovation','level'] for r in [0.,.002] for e in [750,1500]],
  oscar_grid=[{'rank':r,'epochs':250,'interpretation':i} for r in [5,8] for i in ['piecewise','laplace-mle']],
  purpose='Select main baseline configuration on public validation, never test truth; neural full author architectures unchanged.')
 out,hashes=begin_run(('tuning_time_corrected_' if args.time_only else 'tuning_')+scene,cfg);starttime=time.time();d=scene_data(scene);net,R,pv,info=train(d,11,450)
 save_json(out/'prior.json',info);rows=[]
 for block,s in enumerate([int(d['te']+.25*(d['ve']-d['te'])),int(d['te']+.65*(d['ve']-d['te']))]):
  truth,mu=episode(d,net,s,8);world=dict(N=2048,eps=4.,rho=.6,alpha=0.);records=draw_records(truth,mu,d,world,711+block)
  counts,rad,centers,ng,views,_=encode(records,mu,d,R,world,811+block,False);preds={}
  for name in (['TIME-DMF'] if args.time_only else ['TIME-DMF','TTDI']):
   for c,conf in enumerate(cfg['neural_grid']):
    defaults={'lr':.0005,'dropout':.2} if name=='TTDI' else {'lr':.001}
    st=time.time();pred,diag=train_neural(name,counts,mu,rad,centers,4.,views,seed=11,times=query_times(d,s),**defaults,**conf)
    pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);rmse=float(np.sqrt(np.mean((pred-truth)**2)))
    rows.append(dict(scene=scene,block=block,method=name,config=c,rmse=rmse,seconds=time.time()-st,**conf))
    preds[f'{name}_{c}']=pred;save_json(out/f'{name}_{block}_{c}.json',diag);write_rows(out/'metrics.csv',rows)
    print('TUNE',scene,block,name,c,round(rmse,4),flush=True)
  val,part=oscar_input(records,d)
  for c,conf in enumerate([] if args.time_only else cfg['oscar_grid']):
   pred=[]
   for site in range(truth.shape[0]):
    z,_=oscar(val[site],part[site],4.,seed=11,**conf);node=np.minimum(3,np.searchsorted([0,.25,.5,.75,1],np.linspace(0,1,8),side='right')-1)
    pred.append(d['lo'][site]+(d['hi'][site]-d['lo'][site])*z[:,node])
   pred=np.clip(np.array(pred),d['lo'][:,None,None],d['hi'][:,None,None]);rmse=float(np.sqrt(np.mean((pred-truth)**2)))
   rows.append(dict(scene=scene,block=block,method='OSCAR',config=c,rmse=rmse,seconds=0.,base_mode=conf['interpretation'],output_reg=conf['rank'],epochs=conf['epochs']))
   preds[f'OSCAR_{c}']=pred;print('TUNE',scene,block,'OSCAR',c,round(rmse,4),flush=True)
  np.savez_compressed(out/f'predictions_{block}.npz',truth=truth,mu=mu,**preds);write_rows(out/'metrics.csv',rows)
 chosen=json.loads((B/'results'/('tuning_'+scene)/'chosen.json').read_text()) if args.time_only else {}
 for name in (['TIME-DMF'] if args.time_only else ['TIME-DMF','TTDI','OSCAR']):
  cs=sorted(set(r['config'] for r in rows if r['method']==name));best=min(cs,key=lambda c:np.mean([r['rmse'] for r in rows if r['method']==name and r['config']==c]))
  chosen[name]=cfg['oscar_grid' if name=='OSCAR' else 'neural_grid'][best]
  if name=='TTDI':chosen[name]={**chosen[name],'lr':.0005,'dropout':.2}
  elif name=='TIME-DMF':chosen[name]={**chosen[name],'lr':.001}
 save_json(out/'chosen.json',chosen);end_run(out,hashes,rows,starttime)

if __name__=='__main__':main()
