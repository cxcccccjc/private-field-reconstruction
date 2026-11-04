from common import *
from experiment_io import *
from residual_prior import install_for_scene
from data_and_prior import scene_data,train,episode
from protocol import draw_records,encode
from paper_baselines import train_neural
import argparse,time,json

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);args=ap.parse_args();scene=args.scene;install_for_scene(scene)
 configs=[dict(base_mode=b,output_reg=r,epochs=1500) for b in ['innovation','level'] for r in [0.,.002,.02,.2]]
 out,hashes=begin_run('tuning_v4_'+scene,{'scene':scene,'epsilon':[1.,4.],'configs':configs,'split':'public validation only','purpose':'Tune original loss family under both privacy levels before new test episodes'});started=time.time();rows=[];d=scene_data(scene);net,R,pv,info=train(d,101,450);chosen={}
 for eps in [1.,4.]:
  scores={}
  for block,s in enumerate([int(d['te']+.25*(d['ve']-d['te'])),int(d['te']+.65*(d['ve']-d['te']))]):
   truth,mu=episode(d,net,s,8);world=dict(N=2048,eps=eps,rho=.6,alpha=0.);rec=draw_records(truth,mu,d,world,11071+block)
   counts,rad,centers,ng,views,_=encode(rec,mu,d,R,world,13091+block,False)
   for name in ['TIME-DMF','TTDI']:
    for i,config in enumerate(configs):
     defaults={'lr':.0005,'dropout':.2} if name=='TTDI' else {'lr':.001}
     pred,diag=train_neural(name,counts,mu,rad,centers,eps,views,seed=101,times=query_times(d,s),**defaults,**config)
     pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);rmse=float(np.sqrt(np.mean((pred-truth)**2)))
     rows.append(dict(scene=scene,epsilon=eps,block=block,method=name,config=i,rmse=rmse,**config));scores.setdefault((name,i),[]).append(rmse)
     save_json(out/f'{eps}_{block}_{name}_{i}.json',diag);write_rows(out/'metrics.csv',rows);print('TUNE-V4',scene,eps,block,name,i,round(rmse,4),flush=True)
  chosen[str(eps)]={}
  for name in ['TIME-DMF','TTDI']:
   i=min(range(len(configs)),key=lambda i:np.mean(scores[name,i]));chosen[str(eps)][name]={**configs[i],**({'lr':.0005,'dropout':.2} if name=='TTDI' else {'lr':.001})}
 # Original OSCAR ranks/numerical paths were separately tuned on public data.
 old=json.loads((B/'results'/('tuning_time_corrected_'+scene)/'chosen.json').read_text())
 for eps in chosen:chosen[eps]['OSCAR']=old['OSCAR']
 save_json(out/'chosen.json',chosen);end_run(out,hashes,rows,started)

if __name__=='__main__':main()
