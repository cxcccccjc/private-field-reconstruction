"""Fresh metadata-locked test comparison. No parameter selection uses test truth."""
from round_common import *
from validate_models import public_assets,WORLDS
from data_and_prior import scene_data,episode
from protocol import draw_records,encode
from experiment_io import query_times
from inference import fitted_model,previous_model
from baseline_validation import (load_selection,predict_author,pckv_variants,
    resolve_pckv_gamma,predict_oscar_context,predict_oscar_native)
import argparse

SEEDS=[101,211,307,401,503]
PRIOR_SEED={101:101,211:211,307:307,401:101,503:211}
DEADLINE=1791435716

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True)
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1)
    ap.add_argument('--blocks',type=int,default=20);args=ap.parse_args();scene=args.scene
    d=scene_data(scene);split=json.loads((ROOT/'test_split_lock.json').read_text())
    starts=split[scene]['starts'][:args.blocks]
    model=json.loads((ROOT/'frozen_model.json').read_text())
    neural=load_selection(scene,'neural','uniform');pckv=load_selection(scene,'pckv');oscar=load_selection(scene,'oscar')
    methods=['our','our (previous)','TIME-DMF','TTDI','OSCAR',
             'OSCAR+public-context (4 cells)','OSCAR+public-context (8 cells)',
             'PCKV-GRR (7 cells)','PCKV-GRR+public-prior (7 cells)',
             'PCKV-GRR+calibrated-center (7 cells)','PCKV-GRR+calibrated-context (7 cells)']
    config=dict(scene=scene,starts=starts,seeds=SEEDS,public_prior_seed=PRIOR_SEED,worlds=WORLDS,
         methods=methods,chunk=args.chunk,chunks=args.chunks,
         test_split_sha256=digest(ROOT/'test_split_lock.json'),model_sha256=digest(ROOT/'frozen_model.json'),
         neural_selection=neural,pckv_selection=pckv,oscar_selection=oscar,
         privacy='one complete event eps-LDP per worker/site/window; episode eight events consumes eight eps',
         target='real public sensor reference fields, simulated heterogeneous continuous-time worker events',
         selection='ALL model and author parameters frozen from public validation before test',
         timing='CPU fit process within this run; shared public predictor and encoding outside fit clock; parallel run is not isolated latency benchmark',
         deadline_unix=DEADLINE)
    out,hashes=begin_run(f'main_{scene}_{args.chunk}',config);began=time.time();rows=[]
    jobs=[(seed,b,w) for seed in SEEDS for b in range(len(starts)) for w in range(len(WORLDS))]
    jobs=jobs[args.chunk::args.chunks];assets={};stopped=False
    for seed,b,w in jobs:
        if time.time()>=DEADLINE:stopped=True;break
        prior_seed=PRIOR_SEED[seed]
        if prior_seed not in assets:assets[prior_seed]=public_assets(scene,prior_seed,d)
        net,R,pv,errors=assets[prior_seed];truth,mu=episode(d,net,int(starts[b]));world=WORLDS[w]
        rec=draw_records(truth,mu,d,world,seed+b*23+w*101)
        codec_seed=seed+b*41+w*301
        counts,rad,centers,ng,views,_=encode(rec,mu,d,R,world,codec_seed,True)
        cu,ru,ceu,nu,vu,_=encode(rec,mu,d,R,world,codec_seed,False)
        label=f'{scene}_{seed}_{b}_{w}'
        np.savez_compressed(out/f'packet_{label}.npz',counts=counts,rad=rad,centers=centers,ng=ng,views=views,
            counts_uniform=cu,rad_uniform=ru,centers_uniform=ceu,ng_uniform=nu,views_uniform=vu,
            mu=mu,R=R,pvar=pv,errors=errors,truth=truth,start=starts[b],codec_seed=codec_seed,prior_seed=prior_seed)
        predictions={};diagnostics={};pq=query_times(d,int(starts[b]));eps_key=str(float(world['eps']))
        gamma=resolve_pckv_gamma(pckv,world['eps'],world['N'])
        ps=time.time();pckv_fields,pckv_diag=pckv_variants(rec,mu,d,R,world,errors,seed=codec_seed,gamma=gamma);pckv_seconds=time.time()-ps
        previous=None;previous_seconds=None
        for method in methods:
            st=time.time()
            if method=='our':
                pred,diag=fitted_model(scene,counts,mu,rad,centers,ng,pv,world['eps'],views,errors,model,world['alpha'],seed)
                if model[scene]['config'] is None:previous=pred.copy();previous_seconds=time.time()-st
            elif method=='our (previous)':
                if previous is not None:pred=previous;diag={'identical_frozen_rule':True,'fit_seconds_reused':previous_seconds}
                else:pred,diag=previous_model(counts,mu,rad,centers,ng,pv,world['eps'],views,world['alpha'],seed)
            elif method in ['TIME-DMF','TTDI']:
                choice=neural['neural'][eps_key][method]
                pred,diag=predict_author(method,cu,mu,ru,ceu,world['eps'],vu,errors,choice,seed=seed,times=pq)
            elif method=='OSCAR':
                choice=oscar['oscar'][eps_key]['4']
                pred,diag=predict_oscar_native(rec,d,world,choice['configuration'],seed=seed)
            elif method.startswith('OSCAR+'):
                K=8 if '8 cells' in method else 4;choice=oscar['oscar'][eps_key][str(K)]
                pred,diag=predict_oscar_context(rec,mu,d,R,world,errors,choice,choice['configuration'],K=K,seed=seed)
            else:pred=pckv_fields[method];diag=pckv_diag
            seconds=time.time()-st
            if method.startswith('PCKV'):seconds=pckv_seconds
            if method=='our (previous)' and previous is not None:seconds=previous_seconds
            pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
            rows.append(dict(scene=scene,seed=seed,prior_seed=prior_seed,block=b,start=starts[b],world=w,method=method,
                N=world['N'],eps=world['eps'],rho=world['rho'],alpha=world['alpha'],attack=world['attack'],
                rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),
                physical_rmse=float(np.sqrt(np.mean((err*d['std'][:,None,None])**2))),seconds=seconds,targets=err.size))
            predictions[method]=pred;diagnostics[method]=diag
            print('MAIN',label,method,round(rows[-1]['rmse'],5),round(seconds,2),flush=True)
            write_rows(out/'metrics.csv',rows)
        np.savez_compressed(out/f'predictions_{label}.npz',truth=truth,mu=mu,**predictions)
        save_json(out/f'diagnostic_{label}.json',diagnostics)
    save_json(out/'completion.json',dict(stopped_by_time=stopped,expected_cases=len(jobs),
              completed_cases=len(rows)//len(methods),expected_rows=len(jobs)*len(methods),actual_rows=len(rows)))
    end_run(out,hashes,rows,began)

if __name__=='__main__':main()
