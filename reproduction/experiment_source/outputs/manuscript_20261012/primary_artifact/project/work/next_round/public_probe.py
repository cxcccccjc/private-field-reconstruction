from round_common import *
from data_and_prior import scene_data,episode,TimePrior
from residual_prior import install_for_scene
from protocol import draw_records,encode
from mechanism import adaptive_fit
from model_upgrade import covariance_calibration,map_fit
import argparse

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene',required=True); args=ap.parse_args(); scene=args.scene
    install_for_scene(scene)
    import data_and_prior as dp
    d=scene_data(scene); mid=(d['te']+d['ve'])//2
    net=dp.TimePrior(d['y'].shape[1])
    old=OLD/'results'/('confirmatory_v4_'+scene)
    net.load_state_dict(torch.load(old/'prior_101.pt',map_location='cpu',weights_only=True)); net.eval()
    info=json.loads((old/'prior_101.json').read_text()); R=np.array(info['R']); pvar=np.array(info['prior_variance'])
    calibration_starts=np.arange(d['te']+8,mid-8,8)
    errors=[]
    for s in calibration_starts:
        truth,mu=episode(d,net,int(s)); errors.append(truth-mu)
    errors=np.array(errors)
    starts=np.unique(np.linspace(mid+16,d['ve']-16,3,dtype=int))
    configs=[dict(kind=k,shrink=.5,bias=b,scale=z) for k in ['diagonal','within-window','joint']
             for b in [False,True] for z in [.5,2.,8.]]
    worlds=[dict(N=2048,eps=e,rho=r,alpha=0.,attack='positive') for e,r in [(4.,.6),(1.,.6),(4.,.2)]]
    out,hashes=begin_run('public_probe_'+scene,dict(scene=scene,calibration_starts=calibration_starts,
             validation_starts=starts,configs=configs,worlds=worlds,seed=101,
             selection='public validation sensor labels only; zero current test labels'))
    began=time.time(); rows=[]
    for block,s in enumerate(starts):
        truth,mu=episode(d,net,int(s))
        for w,world in enumerate(worlds):
            rec=draw_records(truth,mu,d,world,101+block*23+w*101)
            counts,rad,centers,ng,views,_=encode(rec,mu,d,R,world,101+block*41+w*301,True)
            variants=[('old',None)]+[(str(i),cfg) for i,cfg in enumerate(configs)]
            for label,cfg in variants:
                st=time.time()
                if label=='old': pred,diag=adaptive_fit(counts,mu,rad,centers,ng,pvar,world['eps'],views,steps=160,maxrank=7,seed=101)
                else:
                    mean,cov=covariance_calibration(errors,cfg['kind'],cfg['shrink'],cfg['bias'])
                    pred,diag=map_fit(counts,mu,rad,centers,ng,world['eps'],views,mean,cov,scale=cfg['scale'],steps=160,
                                      bounds=(d['lo'],d['hi']),covariance_kind=cfg['kind'])
                pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]); err=pred-truth
                rows.append(dict(scene=scene,block=block,world=w,config=label,rmse=float(np.sqrt(np.mean(err**2))),
                                 mae=float(np.mean(abs(err))),seconds=time.time()-st))
                print(scene,block,w,label,round(rows[-1]['rmse'],4),round(rows[-1]['seconds'],2),flush=True)
                write_rows(out/'metrics.csv',rows)
    scores={k:np.mean([r['rmse'] for r in rows if r['config']==k]) for k in ['old']+[str(i) for i in range(len(configs))]}
    best=min(scores,key=scores.get)
    save_json(out/'chosen.json',dict(scores=scores,best=best,config=None if best=='old' else configs[int(best)],
             validation_gain=1-scores[best]/scores['old'],no_test_truth=True))
    np.savez_compressed(out/'calibration.npz',errors=errors,starts=calibration_starts)
    end_run(out,hashes,rows,began)

if __name__=='__main__': main()
