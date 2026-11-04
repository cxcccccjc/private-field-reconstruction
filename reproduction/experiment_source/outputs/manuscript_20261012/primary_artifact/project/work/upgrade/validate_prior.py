from common import *
from residual_prior import select_prior
import data_and_prior as original
from experiment_io import *
import time

def main():
 out,hashes=begin_run('prior_public_selection',{'scenes':['beijing','metro','occupancy'],'seed':101,'steps':450,'selection':'lowest8-step public validation rollout RMSE across25metadata-selected episodes','architectures':['absolute Time-Mamba head','level-preserving residual Time-Mamba head'],'no_test_truth':True});start=time.time();rows=[];chosen={}
 for scene in ['beijing','metro','occupancy']:
  d=original.scene_data(scene)
  scores={}
  for mode in ['absolute','residual']:
   select_prior(scene,mode);net,R,pv,info=original.train(d,101,450);scores[mode]=info['rollout_validation_rmse']
   rows.append(dict(scene=scene,mode=mode,one_step_rmse=info['validation_rmse'],rollout_rmse=info['rollout_validation_rmse']))
   save_json(out/f'{scene}_{mode}.json',info);torch.save(net.state_dict(),out/f'{scene}_{mode}.pt');print('PRIOR-VALIDATION',rows[-1],flush=True)
  chosen[scene]=min(scores,key=scores.get)
 save_json(out/'chosen.json',chosen);write_rows(out/'metrics.csv',rows);end_run(out,hashes,rows,start)

if __name__=='__main__':main()
