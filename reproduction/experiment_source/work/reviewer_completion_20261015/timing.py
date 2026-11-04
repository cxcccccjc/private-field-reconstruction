"""Isolated one-thread end-to-end replay; launch only after compute workers end."""
from supplement_runtime import *
from external import fit_candidate, pckv4, encode_pckv_all, decode_pckv_author, predict_author, query_times
from external_data import load
import residual_prior, platform

METHODS=['our','Base','Scalar-D10','Scalar-D6','GLS-refit','PCKV-GRR+public-prior','TIME-DMF','TTDI','public']

def run():
    assert len(list((OUT/'external').glob('target_worker_*.json')))==6
    assert len(list((OUT/'external').glob('gls_reselected_worker_*.json')))==3
    pol=read(OUT/'external/policies.json')['policies'];strict=read(OUT/'external/gls_refit_policies.json')['policies'];rows=[]
    for key in ['traffic_la','air_italy','co2_room']:
        dd=load(key);sc=dd['name'];residual_prior.install_for_scene(sc);modeldir=OUT/f'external/models/{key}_101'
        net=dp.TimePrior(1);net.load_state_dict(torch.load(modeldir/'model.pt',map_location='cpu',weights_only=True));net.eval()
        cal=packet(modeldir/'calibration.npz');meta=read(OUT/f'external/data/{key}.json');start=meta['starts']['test'][0]
        for eps in [1.,4.]:
            tag=f'{key}_101_0_0_{eps}';oldpk=packet(OUT/f'external/target_packets/{tag}.npz');reference=packet(OUT/f'external/target_results/{tag}.npz')
            reference['GLS-refit']=packet(OUT/f'external/gls_reselected/{tag}.npz')['prediction']
            truth,mu=dp.episode(dd,net,start);world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
            records=p.draw_records(truth,mu,dd,world,int(oldpk['event_seed']))
            def pipeline(name):
                begin=time.perf_counter();_,mu=dp.episode(dd,net,start);context_done=time.perf_counter()
                if name=='public':pred=mu;enc_done=context_done
                elif name=='Scalar-D6':
                    cnt=d.encode(records,mu,cal['R'],eps,int(oldpk['codec_seed']),bins=2)
                    pk=dict(mu=mu,rad=np.stack([cal['R'],cal['R']],axis=2),pvar=cal['pvar'],errors=cal['errors']);enc_done=time.perf_counter()
                    pred,_=d.scalar(pk,cnt,eps,pol[key][str(eps)][name])
                elif name=='PCKV-GRR+public-prior':
                    cells=pol[key][str(eps)]['PCKV']['cells']
                    if cells==4:cnt=d.encode(records,mu,cal['R'],eps,int(oldpk['codec_seed']),bins=4)
                    else:cnt=encode_pckv_all(records,mu,dd,cal['R'],world,int(oldpk['codec_seed']),centered=True)
                    enc_done=time.perf_counter()
                    pred=pckv4(cnt,mu,cal['R'],eps) if cells==4 else decode_pckv_author(cnt,mu,cal['R'],eps)
                else:
                    pk,_=p.GENERALIZED_ENCODE(records,mu,dd,cal['R'],world,int(oldpk['codec_seed']),'comp','residual')
                    pk.update(mu=mu,pvar=cal['pvar'],errors=cal['errors'],lo=dd['lo'],hi=dd['hi']);enc_done=time.perf_counter()
                    if name in ['our','Base']:
                        pred,_=base_fit(sc,pk,eps,int(oldpk['fit_seed']))
                        if name=='our':
                            cf=pol[key][str(eps)]['our'];aux,_=fit_candidate(sc,pk,eps,cf['partner'],cf['config']);pred=pred+cf['weight']*(aux-pred)
                    elif name=='Scalar-D10':pred,_=fit_candidate(sc,pk,eps,name,pol[key][str(eps)][name])
                    elif name=='GLS-refit':
                        with physical_bounds(sc,dd['lo'],dd['hi']):_,pred,_=gls_refined(sc,pk,eps,strict[key][str(eps)]['config'])
                    else:pred,_=predict_author(name,pk['counts'],mu,pk['rad'],pk['centers'],eps,list(pk['views']),pk['errors'],pol[key][str(eps)][name],seed=int(oldpk['fit_seed']),times=query_times(dd,start))
                pred=np.clip(pred,dd['lo'][:,None,None],dd['hi'][:,None,None]);end=time.perf_counter()
                delta=float(np.max(abs(pred-reference[name])));assert delta<1e-8,(key,eps,name,delta)
                return dict(total_seconds=end-begin,context_seconds=context_done-begin,encode_aggregate_seconds=enc_done-context_done,
                    reconstruction_seconds=end-enc_done,replay_max_difference=delta)
            # Fixed warm-up and five complete sequential measurements per method.
            for name in METHODS:pipeline(name)
            for rep in range(5):
                order=np.random.default_rng(20151015+rep).permutation(METHODS)
                for name in order:
                    row=dict(dataset=key,eps=eps,method=str(name),repeat=rep,**pipeline(str(name)));rows.append(row)
            print('ISOLATED TIMING',key,eps,flush=True)
    dest=OUT/'timing';dest.mkdir(exist_ok=True);df=pd.DataFrame(rows);df.to_csv(dest/'runs.csv',index=False)
    sm=df.groupby(['dataset','eps','method'],as_index=False).agg(total_median_s=('total_seconds','median'),
        total_min_s=('total_seconds','min'),total_max_s=('total_seconds','max'),context_median_s=('context_seconds','median'),
        encode_aggregate_median_s=('encode_aggregate_seconds','median'),reconstruction_median_s=('reconstruction_seconds','median'))
    sm.to_csv(dest/'summary.csv',index=False)
    save(dest/'contract.json',dict(completed_utc=stamp(),runs=len(rows),threads=torch.get_num_threads(),python=platform.python_version(),
        system=platform.platform(),processor=platform.processor(),logical_processors=os.cpu_count(),
        torch=torch.__version__,numpy=np.__version__,scipy=__import__('scipy').__version__,
        procedure='One fixed first target episode per dataset/budget, one fixed predictor/report draw, one full warm-up and five sequential repeated full pipelines. Fixed randomized method order per repetition. Other experiment workers completed before launch.',
        included='Eight-window public neural rollout, exclusive vectorized client encoding and aggregation, complete chosen server reconstruction and final clipping.',
        excluded='Raw event simulation, offline public training/policy selection, file I/O, model loading, network transmission, phone hardware effects.',
        interpretation='Measured local batched replay wall time, not smartphone end-to-end latency. Five medians use the same episode; no workload-distribution generalization.'))

if __name__=='__main__':run()
