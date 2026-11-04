"""Confirm model choice on fresh public validation targets and other seeds."""
from round_common import *
from data_and_prior import scene_data,episode
from residual_prior import install_for_scene
from protocol import draw_records,encode
from mechanism import adaptive_fit
from model_upgrade import covariance_calibration,map_fit
from split_lock import public_starts
import argparse

WORLDS=[dict(N=2048,eps=4.,rho=.6,alpha=0.,attack='positive'),
        dict(N=512,eps=4.,rho=.6,alpha=0.,attack='positive'),
        dict(N=4096,eps=4.,rho=.6,alpha=0.,attack='positive'),
        dict(N=2048,eps=1.,rho=.6,alpha=0.,attack='positive'),
        dict(N=2048,eps=4.,rho=.2,alpha=0.,attack='positive'),
        dict(N=2048,eps=4.,rho=.6,alpha=.05,attack='positive')]

def public_assets(scene,seed,d=None):
    install_for_scene(scene)
    import data_and_prior as dp
    d=scene_data(scene) if d is None else d
    net=dp.TimePrior(d['y'].shape[1]);old=OLD/'results'/('confirmatory_v4_'+scene)
    net.load_state_dict(torch.load(old/f'prior_{seed}.pt',map_location='cpu',weights_only=True));net.eval()
    info=json.loads((old/f'prior_{seed}.json').read_text());R=np.array(info['R']);pv=np.array(info['prior_variance'])
    starts=np.arange(d['te']+8,(d['te']+d['ve'])//2-8,8);errors=[]
    for s in starts:
        truth,mu=episode(d,net,int(s));errors.append(truth-mu)
    return net,R,pv,np.array(errors)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);args=ap.parse_args();scene=args.scene
    d=scene_data(scene);starts=public_starts(d,8)
    probe=json.loads((ROOT/'results'/('public_probe_'+scene)/'chosen.json').read_text())
    cfg=probe['config']
    candidates=['old'] if cfg is None else ['old','candidate']
    out,hashes=begin_run(f'validation_{scene}_{args.chunk}',dict(scene=scene,starts=starts,candidate=cfg,
                      seeds=[211,307],worlds=WORLDS,improvement_gate=.10,
                      scope='public validation only; fresh targets versus initial 3-block probe',
                      chunk=args.chunk,chunks=args.chunks))
    began=time.time();rows=[]
    jobs=[(seed,b,w) for seed in [211,307] for b in range(len(starts)) for w in range(len(WORLDS))]
    jobs=jobs[args.chunk::args.chunks]
    assets={}
    for seed,b,w in jobs:
        if seed not in assets:assets[seed]=public_assets(scene,seed,d)
        net,R,pv,errors=assets[seed];truth,mu=episode(d,net,int(starts[b]));world=WORLDS[w]
        rec=draw_records(truth,mu,d,world,seed+b*23+w*101)
        counts,rad,centers,ng,views,_=encode(rec,mu,d,R,world,seed+b*41+w*301,True)
        label=f'{scene}_{seed}_{b}_{w}'
        np.savez_compressed(out/f'packet_{label}.npz',counts=counts,rad=rad,centers=centers,ng=ng,
                            views=views,mu=mu,R=R,pvar=pv,truth=truth,errors=errors,start=starts[b])
        predictions={}
        for name in candidates:
            st=time.time()
            if name=='old':pred,diag=adaptive_fit(counts,mu,rad,centers,ng,pv,world['eps'],views,world['alpha'],steps=160,maxrank=7,seed=seed)
            else:
                mean,cov=covariance_calibration(errors,cfg['kind'],cfg['shrink'],cfg['bias'])
                pred,diag=map_fit(counts,mu,rad,centers,ng,world['eps'],views,mean,cov,world['alpha'],cfg['scale'],
                                  bounds=(d['lo'],d['hi']),covariance_kind=cfg['kind'])
            pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
            rows.append(dict(scene=scene,seed=seed,block=b,world=w,method=name,rmse=float(np.sqrt(np.mean(err**2))),
                             mae=float(np.mean(abs(err))),seconds=time.time()-st))
            predictions[name]=pred
            write_rows(out/'metrics.csv',rows)
            print(scene,seed,b,w,name,round(rows[-1]['rmse'],4),flush=True)
        np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,**predictions)
    end_run(out,hashes,rows,began)

if __name__=='__main__':main()
