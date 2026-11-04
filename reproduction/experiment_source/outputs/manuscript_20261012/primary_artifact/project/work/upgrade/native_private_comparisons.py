from common import *
from experiment_io import *
from data_and_prior import scene_data
from protocol import draw_records,encode,oscar_input
from paper_baselines import train_neural,nano,mix_td
from mechanism import CUTS,GRID
import time,json

def nano_every_update(values,presence,total,seed):
 rng=np.random.default_rng(seed);T=values.shape[1];rows=[];prev=None
 for t in range(T):
  z=values[:,t]+rng.laplace(0,T/total,values[:,t].shape)
  prev,_=mix_td(z,presence[:,t].astype(bool),prev);rows.append(prev.copy())
 return np.array(rows),{'epsilon_spent':total,'release_times':T,'CUD':False}

def main():
 out,hashes=begin_run('native_private_tracks',{'scenes':['beijing','metro','occupancy'],'seeds':[101,211,307],'blocks':[0,1,2],
  'TTDI':'verified public calibration tasks from a past validation segment; latest verification scores; weighted private moments implement trust loss family; no current raw truth as input',
  'NANO':'Eq3 numerical MixTD, CUD, accumulated budget; value privacy with public participation and bins; separate scope, not included in full-event ranking',
  'scope':'TTDI verified-history is a stronger-information comparator; NANO preserves native public-support scope'});started=time.time();rows=[]
 for scene in ['beijing','metro','occupancy']:
  src=B/'results'/('confirmatory_v3_'+scene);worlds=json.loads((src/'lock.json').read_text())['grid'];d=scene_data(scene);chosen=json.loads((src/'lock.json').read_text())['neural_configs'];preds={}
  for seed in [101,211,307]:
   for block in range(3):
    label=f'{scene}_{seed}_{block}_5';p=np.load(src/f'packet_{label}.npz');world=worlds[5];truth=p['truth'];mu=p['mu']
    rec=draw_records(truth,mu,d,world,seed+block*23+5*101)
    # Past public gold-task readings provide verification outcomes, never labels.
    rng=np.random.default_rng(seed+1099);C,N=rec['bad'].shape;public_truth=d['y'][d['te']+10:d['te']+18].mean(axis=-1).T
    reading=public_truth[:,:,None]+rng.normal(0,.01,(C,8,N));reading+=rec['bad'][:,None,:]*.8
    success=(np.abs(reading-public_truth[:,:,None])<.04).sum(axis=1);trust=(1+success)/10
    co,ra,ce,ng,vs,worker=encode(rec,mu,d,p['R'],world,seed+block*41+5*301,False)
    weighted=np.zeros_like(co,dtype=float)
    for c in range(C):
     for t in range(8):
      for g in range(2):
       ix=worker['g'][c,t]==g;weighted[c,t,g]=np.bincount(worker['z'][c,t,ix],weights=trust[c,ix]**2,minlength=10)
    pred,diag=train_neural('TTDI',weighted,mu,ra,ce,world['eps'],vs,seed=seed,times=p['query_times'],**chosen['TTDI'])
    pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
    rows.append(dict(scene=scene,seed=seed,block=block,world=5,method='TTDI+verified-history',scope='complete current-event privacy, public past verification',rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),epsilon_spent=32.,seconds=0.))
    save_json(out/f'TTDI_{label}.json',{'verification_trust':trust,'success_counts':success,'training':diag});np.savez_compressed(out/f'TTDI_{label}.npz',truth=truth,prediction=pred)
    print('NATIVE-PRIVATE',scene,seed,block,'TTDI+verified-history',round(rows[-1]['rmse'],4),flush=True);write_rows(out/'metrics.csv',rows)
    # Native NANO: a clean stream at anchor privacy; event support is public.
    if seed==307:continue
    label=f'{scene}_{seed}_{block}_0';p=np.load(src/f'packet_{label}.npz');world=worlds[0];truth=p['truth'];mu=p['mu'];rec=draw_records(truth,mu,d,world,seed+block*23)
    value,presence=oscar_input(rec,d)
    for method in ['NANO','NANO+public-prior','NANO without CUD']:
     predictions=[];diags=[]
     for c in range(C):
      vv=value[c];pp=presence[c];center=None
      if method!='NANO':
       mids=(CUTS[0][:-1]+CUTS[0][1:])/2;center=np.array([np.interp(mids,GRID,mu[c,t]) for t in range(8)])
       vv=np.zeros_like(value[c]);rad=p['R'][c];key=np.minimum(3,np.searchsorted(CUTS[0],rec['u'][c],side='right')-1)
       for t in range(8):
        ix=np.flatnonzero(rec['A'][c,t]);kk=key[t,ix];vv[ix,t,kk]=np.clip((rec['y'][c,t,ix]-center[t,kk]+rad[t])/(2*rad[t]),0,1)
      tr,de=nano_every_update(vv,pp,32.,seed) if method=='NANO without CUD' else nano(vv,pp,32.,seed)
      if center is None:field=d['lo'][c]+(d['hi'][c]-d['lo'][c])*tr
      else:field=center+p['R'][c,:,None]*(2*tr-1)
      node=np.minimum(3,np.searchsorted(CUTS[0],GRID,side='right')-1);predictions.append(field[:,node]);diags.append(de)
     pred=np.clip(np.array(predictions),d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
     rows.append(dict(scene=scene,seed=seed,block=block,world=0,method=method,scope='native value privacy, participation/time bins public',rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),epsilon_spent=max(de['epsilon_spent'] for de in diags),seconds=0.))
     assert rows[-1]['epsilon_spent']<=32+1e-9
     save_json(out/f'{method}_{label}.json',diags);np.savez_compressed(out/f'{method}_{label}.npz',truth=truth,prediction=pred)
     print('NATIVE-PRIVATE',scene,seed,block,method,round(rows[-1]['rmse'],4),flush=True);write_rows(out/'metrics.csv',rows)
 end_run(out,hashes,rows,started)

if __name__=='__main__':main()
