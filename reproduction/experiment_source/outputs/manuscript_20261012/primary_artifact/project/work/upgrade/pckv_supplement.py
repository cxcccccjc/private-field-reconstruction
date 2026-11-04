from common import *
from experiment_io import *
from mechanism import clock_estimate,PBI,QU,QW,CUTS,GRID,IP
import argparse,json,time

def pckv_algorithm4(counts,epsilon):
 n=counts.sum(axis=-1,keepdims=True);q=1/(np.exp(epsilon)+9);lam=1-10*q
 pair=counts.reshape(*counts.shape[:-1],5,2)
 f=np.clip((pair.sum(-1)-2*n*q)/(n*lam),1/n,1.)
 nn=np.clip((pair-n[...,None]*q)/lam,0.,n[...,None]*f[...,None])
 mean=(nn[...,0]-nn[...,1])/(n*f)
 return f,mean

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--tag',default='confirmatory_v3');args=ap.parse_args();started=time.time();rows=[]
 out,hashes=begin_run('PCKV-GRR_supplement',{'source':args.tag,'paper':'PCKV USENIX Security2020 Algorithm1/3/4, Eq13/14, optimized Lemma3 ell1,dprime5',
  'privacy':'exact same single-event uniform packet as main models, epsilon-LDP,4bits','adapters':'raw bin mean; public neural residual query adapter (identified separately)'})
 for scene in ['beijing','metro','occupancy']:
  src=B/'results'/(args.tag+'_'+scene);worlds=json.loads((src/'lock.json').read_text())['grid'];d=None
  for path in sorted(src.glob('packet_*.npz')):
   tokens=path.stem.split('_');seed,block,w=map(int,tokens[-3:]);cfg=worlds[w];p=np.load(path);counts=p['counts_uniform'];mu=p['mu'];f,m=pckv_algorithm4(counts,cfg['eps'])
   node=np.minimum(3,np.searchsorted(CUTS[0],GRID,side='right')-1);Bv=p['rad_uniform'][:,:,1];center=p['centers_uniform'][:,:,1,0]
   raw=center[:,:,None]+Bv[:,:,None]*m[:,:,1,:4][:,:,node]
   small=mu+p['rad_uniform'][:,:,0,None]*m[:,:,0,:4][:,:,node]
   for method,pred in [('PCKV-GRR',raw),('PCKV-GRR+public-prior',small)]:
    pred=np.clip(pred,(center-Bv)[:,:,None],(center+Bv)[:,:,None])
    err=pred-p['truth'];rows.append(dict(scene=scene,seed=seed,block=block,world=w,method=method,**cfg,rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),seconds=0.))
   np.savez_compressed(out/path.name,truth=p['truth'],**{'PCKV-GRR':raw,'PCKV-GRR+public-prior':small})
 write_rows(out/'metrics.csv',rows);end_run(out,hashes,rows,started)

if __name__=='__main__':main()
