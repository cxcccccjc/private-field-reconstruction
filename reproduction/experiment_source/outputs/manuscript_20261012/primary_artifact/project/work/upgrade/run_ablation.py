from common import *
from experiment_io import *
from data_and_prior import scene_data
from protocol import draw_records,encode
from mechanism import *
import argparse,time,json

def fixed_order(counts,mu,rad,centers,ng,pvar,eps,views,alpha,seed,rank=4,steps=160):
 rng=np.random.default_rng(seed);tr=np.empty_like(counts)
 for ix in np.ndindex(counts.shape[:-1]):tr[ix]=rng.multivariate_hypergeometric(counts[ix].astype(int),int(.8*counts[ix].sum()))
 val=counts-tr;nt=tr[0,0].sum(-1);nv=val[0,0].sum(-1);clock=clock_estimate(counts,eps,views);score=[]
 for mode in ['innovation','level']:
  base=mu if mode=='innovation' else np.zeros_like(mu);pv=pvar if mode=='innovation' else np.ones_like(pvar)
  _,diag=fit(tr,base,rad,centers,nt,pv,eps,views,rank,0.,steps,clock_cut=True,clock_override=clock)
  field=base@IP.T+np.einsum('ctk,qk->ctq',diag['coeff'],NODAL_Q[:,:rank]);pp=law(torch.tensor(field),None,torch.tensor(rad),torch.tensor(centers),torch.tensor(clock[...,1:]),eps,views).numpy()
  score.append(-(val*np.log(np.maximum(pp,1e-12))).sum(axis=(-1,-2))+(1 if mode=='level' else 0))
 choose=np.argmin(np.stack(score),axis=0);out=np.empty_like(mu)
 for k,mode in enumerate(['innovation','level']):
  base=mu if mode=='innovation' else np.zeros_like(mu);pv=pvar if mode=='innovation' else np.ones_like(pvar)
  pred,_=fit(counts,base,rad,centers,ng,pv,eps,views,rank,alpha,steps,clock_cut=alpha<=0)
  out[choose==k]=pred[choose==k]
 return out,{'rank':rank,'selected_base':choose.tolist()}

def change_profile(packet,eps,alpha,our_diag,mode):
 counts=packet['counts_multi'];mu=packet['mu'];ng=packet['ng'];ranks=np.array(our_diag['selected_rank']);bases=np.array(our_diag['selected_base']);out=np.empty_like(mu)
 for rank in np.unique(ranks):
  for base_mode in ['innovation','level']:
   mask=(ranks==rank)&(bases==base_mode)
   if not mask.any():continue
   base=mu if base_mode=='innovation' else np.zeros_like(mu);pv=packet['pvar'] if base_mode=='innovation' else np.ones_like(packet['pvar'])
   pred,_=fit(counts,base,packet['rad'],packet['centers'],ng,pv,eps,[0,0,1,1],int(rank),alpha,160,profile=mode,clock_cut=False)
   out[mask]=pred[mask]
 return out,{'fixed_private_selection':True,'profile':mode}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--source-tag',default='confirmatory_v3');args=ap.parse_args();scene=args.scene
 source=B/'results'/(args.source_tag+'_'+scene);worlds=json.loads((source/'lock.json').read_text())['grid']
 variants=['our-uniform','our-innovation-only','our-fixed-rank4','our-joint-clock','our-no-public-prior','prior-only','our-no-robust','our-independent-cap']
 cfg=dict(scene=scene,seeds=[101,211,307],worlds=[0,3,5],variants=variants,source=args.source_tag,
  purpose='Matched single-component changes on frozen packets; no-public-prior changes public encoder centers and decoder together; all other variants reuse identical counts')
 out,hashes=begin_run('ablation_'+scene,cfg);started=time.time();rows=[];d=scene_data(scene)
 for seed in cfg['seeds']:
  for block in range(3):
   for w in cfg['worlds']:
    world=worlds[w];label=f'{scene}_{seed}_{block}_{w}';p=np.load(source/f'packet_{label}.npz');mu=p['mu'];truth=p['truth'];predictions={};diag={}
    base_diag=json.loads((source/f'diagnostic_{label}.json').read_text())['our']
    for variant in variants:
     if variant in ['our-no-robust','our-independent-cap'] and w!=5:continue
     st=time.time()
     if variant=='our-uniform':pred,de=adaptive_fit(p['counts_uniform'],mu,p['rad_uniform'],p['centers_uniform'],p['ng_uniform'],p['pvar'],world['eps'],[0,0],world['alpha'],steps=160,maxrank=7,seed=seed)
     elif variant=='our-innovation-only':pred,de=adaptive_fit(p['counts_multi'],mu,p['rad'],p['centers'],p['ng'],p['pvar'],world['eps'],[0,0,1,1],world['alpha'],steps=160,maxrank=7,seed=seed,dual_base=False)
     elif variant=='our-fixed-rank4':pred,de=fixed_order(p['counts_multi'],mu,p['rad'],p['centers'],p['ng'],p['pvar'],world['eps'],[0,0,1,1],world['alpha'],seed)
     elif variant=='our-joint-clock':pred,de=adaptive_fit(p['counts_multi'],mu,p['rad'],p['centers'],p['ng'],p['pvar'],world['eps'],[0,0,1,1],world['alpha'],steps=160,maxrank=7,seed=seed,clock_cut=False)
     elif variant=='prior-only':pred=mu.copy();de={}
     elif variant=='our-no-robust':pred,de=adaptive_fit(p['counts_multi'],mu,p['rad'],p['centers'],p['ng'],p['pvar'],world['eps'],[0,0,1,1],0.,steps=160,maxrank=7,seed=seed)
     elif variant=='our-independent-cap':pred,de=change_profile(p,world['eps'],world['alpha'],base_diag,'independent')
     elif variant=='our-no-public-prior':
      rec=draw_records(truth,mu,d,world,seed+block*23+w*101);zero=np.zeros_like(mu);rv=np.broadcast_to(((d['hi']-d['lo'])/2)[:,None],p['R'].shape)
      co,ra,ce,ng,vs,_=encode(rec,zero,d,rv,world,seed+block*41+w*301,True)
      pred,de=adaptive_fit(co,zero,ra,ce,ng,np.ones_like(p['pvar']),world['eps'],vs,world['alpha'],steps=160,maxrank=7,seed=seed)
     pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
     rows.append(dict(scene=scene,seed=seed,block=block,world=w,method=variant,**world,rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),seconds=time.time()-st))
     predictions[variant]=pred;diag[variant]=de;print('ABLATION',label,variant,round(rows[-1]['rmse'],4),flush=True)
    np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,**predictions);save_json(out/f'diagnostic_{label}.json',diag);write_rows(out/'metrics.csv',rows)
 end_run(out,hashes,rows,started)

if __name__=='__main__':main()
