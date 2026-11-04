"""Official archive -> preprocessing -> public rollout -> events -> reports -> our."""
from supplement_runtime import *
from external_data import prepare, load
from external import fit_candidate
import residual_prior

def run():
    # Archives must be downloaded with contract_and_download.py; no network on import.
    prepare();pol=read(OUT/'external/policies.json')['policies'];rows=[]
    for key in ['air_italy','traffic_la','co2_room']:
        dd=load(key);meta=read(OUT/f'external/data/{key}.json');sc=dd['name'];residual_prior.install_for_scene(sc)
        modeldir=OUT/f'external/models/{key}_101';net=dp.TimePrior(1)
        net.load_state_dict(torch.load(modeldir/'model.pt',map_location='cpu',weights_only=True));net.eval()
        errs=[]
        for start in meta['starts']['error']:
            tr,mu=dp.episode(dd,net,start);errs.append(tr-mu)
        errors=np.asarray(errs);R=np.maximum(.15,np.quantile(abs(errors),.9,axis=(0,3)))
        pv=np.maximum(.03,np.mean(errors**2,axis=(0,3)))
        start=meta['starts']['test'][0];truth,mu=dp.episode(dd,net,start)
        for ep in [1.,4.]:
            tag=f'{key}_101_0_0_{ep}';source=packet(OUT/f'external/target_packets/{tag}.npz')
            expected=packet(OUT/f'external/target_results/{tag}.npz')
            world=dict(N=2048,eps=ep,rho=.6,alpha=0.,attack='positive')
            records=p.draw_records(truth,mu,dd,world,int(source['event_seed']))
            pk,_=p.GENERALIZED_ENCODE(records,mu,dd,R,world,int(source['codec_seed']),'comp','residual')
            assert np.array_equal(pk['counts'],source['counts'])
            assert np.max(abs(mu-source['mu']))<1e-12 and np.max(abs(errors-source['errors']))<1e-12
            assert np.max(abs(truth-expected['truth']))<1e-12
            pk.update(mu=mu,errors=errors,pvar=pv,lo=dd['lo'],hi=dd['hi'])
            base,_=base_fit(sc,pk,ep,int(source['fit_seed']));policy=pol[key][str(ep)]['our']
            aux,_=fit_candidate(sc,pk,ep,policy['partner'],policy['config']);our=base+policy['weight']*(aux-base)
            difference=float(np.max(abs(our-expected['our'])));assert difference<1e-8
            rows.append(dict(dataset=key,eps=ep,counts_exact=True,context_exact=True,truth_exact=True,
                prediction_max_difference=difference,**metrics(our,truth,dd['std'])))
    dest=OUT/'reproduction';dest.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(dest/'raw_replay_metrics.csv',index=False)
    save(dest/'raw_replay_result.json',dict(passed=True,completed_utc=stamp(),cases=rows,
        scope='Relocated source project, official archives re-parsed, frozen public model checkpoints reused, public errors/radius re-derived, first target episode rebuilt from raw observations, events/reports re-generated, complete our refitted. Six cases; not a full second training/selection run.'))
    print('RAW-ARCHIVE REPLAY PASS',len(rows),flush=True)

if __name__=='__main__':run()
