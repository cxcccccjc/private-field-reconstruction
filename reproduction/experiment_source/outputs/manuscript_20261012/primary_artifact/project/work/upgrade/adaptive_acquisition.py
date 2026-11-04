from common import *
from experiment_io import *
from residual_prior import install_for_scene
import data_and_prior as dm
from design_policy import public_covariance,choose_protocol
from mechanism import IP,QU
import time,json

def wait_file(path):
 start=time.time()
 while not path.exists():
  if time.time()-start>7200:raise TimeoutError(str(path))
  time.sleep(.5)

def forecast_only(d,net,start):
 # Only the eight explicitly public preceding reference windows are read.
 hist=d['y'][start-8:start].copy();out=[]
 with torch.no_grad():
  for t in range(8):
   e=start+t;ix=np.arange(e-8,e)
   pred=net(torch.tensor(hist[-8:][None],dtype=torch.float32),torch.tensor(d['cal'][ix+1][None],dtype=torch.float32),torch.tensor(d['dt'][ix+1][None],dtype=torch.float32))[0,-1].numpy()
   pred=np.clip(pred,d['lo'][:,None],d['hi'][:,None]);hist=np.concatenate([hist,pred[None]]);out.append(pred)
 return np.array(out).transpose(1,0,2)

def main():
 cfg=dict(seeds=[101,211,307],scenes=['beijing','metro','occupancy'],
  design='public predictive second-moment covariance, efficient Fisher information after eliminating clock nuisance, minimum posterior trace; candidate10 or16symbols',
  unknown_sampling='generic initial rho0.5 and uniform Bernstein weights; true simulation rho never read by selector',
  timing='Counterfactual pre-sensing replay: decisions use public prior checkpoint, past reference history and public N/epsilon/R only. No current counts or test truth.',
  decoder='same private-report model/base/order selection and global contamination profile as fixed variants')
 out,hashes=begin_run('adaptive_acquisition_v4',cfg);started=time.time();rows=[];decisions=[]
 for scene in cfg['scenes']:
  src=B/'results'/('confirmatory_v4_'+scene);grid=B/'results'/('grid_v4_'+scene);worlds=json.loads((src/'lock.json').read_text())['grid'];starts=json.loads((src/'split.json').read_text())['starts']
  install_for_scene(scene);d=dm.scene_data(scene);C=d['y'].shape[1];m0=(d['lo']+d['hi'])/2;Bv=(d['hi']-d['lo'])/2
  for seed in cfg['seeds']:
   checkpoint=src/f'prior_{seed}.pt';wait_file(checkpoint);wait_file(src/f'prior_{seed}.json')
   cov=public_covariance(scene,seed,checkpoint);net=dm.TimePrior(C);net.load_state_dict(torch.load(checkpoint,weights_only=True));net.eval()
   info=json.loads((src/f'prior_{seed}.json').read_text());R=np.array(info['R']);save_json(out/f'public_cov_{scene}_{seed}.json',cov)
   for block,start in enumerate(starts):
    mu=forecast_only(d,net,start);raw_center=np.broadcast_to(m0[:,None,None],(C,8,len(QU)));raw_rad=np.broadcast_to(Bv[:,None],(C,8))
    c10=np.stack([mu@IP.T,raw_center,mu@IP.T,raw_center],axis=2);r10=np.stack([R,raw_rad,R,raw_rad],axis=2)
    c16=np.stack([mu@IP.T,raw_center],axis=2);r16=np.stack([R,raw_rad],axis=2)
    for w,world in enumerate(worlds):
     N=world['N'];n10=np.array([int(.3*N),int(.2*N),int(.3*N),N-2*int(.3*N)-int(.2*N)]);n16=np.array([int(.6*N),N-int(.6*N)])
     choice,risk=choose_protocol(mu,r10,c10,n10,r16,c16,n16,world['eps'],cov)
     label=f'{scene}_{seed}_{block}_{w}';save_json(out/f'public_decision_{label}.json',dict(choice=choice,risks=risk,inputs='public only',rho_assumed=.5))
     # Current private predictions/truth enter only after the policy decision.
     wait_file(src/f'diagnostic_{label}.json');wait_file(grid/f'diagnostic_{label}.json')
     p10=np.load(src/f'predictions_{label}.npz');p16=np.load(grid/f'predictions_{label}.npz')
     a=p10['our'];b=p16['our (16 symbols)'];truth=p10['truth'];pred=np.where(choice[:,:,None]==0,a,b)
     err=pred-truth;physical=err*d['std'][:,None,None]
     # Oracle is for selection regret diagnosis, never a deployable method.
     ea=((a-truth)**2).mean(2);eb=((b-truth)**2).mean(2);oracle=np.minimum(ea,eb)
     rows.append(dict(scene=scene,seed=seed,block=block,world=w,method='our',**world,
      rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),physical_rmse=float(np.sqrt(np.mean(physical**2))),
      fraction16=float(choice.mean()),decision_match=float(np.mean(choice==(eb<ea))),oracle_rmse=float(np.sqrt(oracle.mean())),seconds=0.))
     decisions.append(dict(label=label,choice=choice,predicted_risk=risk,true_error10=ea,true_error16=eb))
     np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,our=pred,**{'our (10 symbols)':a,'our (16 symbols)':b});write_rows(out/'metrics.csv',rows)
     print('ADAPTIVE',label,round(rows[-1]['rmse'],4),round(rows[-1]['fraction16'],3),flush=True)
 save_json(out/'selection_diagnostics.json',decisions);end_run(out,hashes,rows,started)

if __name__=='__main__':main()
