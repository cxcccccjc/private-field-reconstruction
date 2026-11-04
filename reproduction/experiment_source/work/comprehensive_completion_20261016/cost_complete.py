"""Sequential full-pipeline timing, followed by an explicitly modeled phone link."""
from completion_env import *
import ast,ctypes,platform,argparse
import external as ex
import forecast_stress as fs
from experiment_io import query_times
tree=ast.parse((ROOT/'work/next_round/cost/server_scaling.py').read_text(encoding='utf8'))
ee=dict(os=os,ctypes=ctypes,np=np)
exec(compile(ast.Module(body=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in ['other_python_pids','process_memory']],type_ignores=[]),'own_process_helpers','exec'),ee)
def register():
    dst=OUT/'cost/contract.json'
    if dst.exists():return
    cs=[dict(scene=sc,eps=ep,mode=mode) for mode in ['original','native','fallback'] for sc in r.SCENES for ep in [1.,4.]]
    save(dst,dict(time=stamp(),cases=cs,repetitions=5,warmups=1,torch_threads=1,
        original_methods=['our','Base','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+prior'],other_methods=['our','Base'],
        pipeline='On-device observations already acquired; timer includes public neural rollout, gate/context selection, simulated batch encoding+histogram construction, and complete reconstruction. No cached Base. Data/model loading and preceding-public calibration excluded. Local batching is not measured phone latency.',
        conditions='Original and native cached real inputs, plus fixed upper-touch forecast injection before encoding to exercise the fallback path. No target outcomes choose a case.',
        stage_timing='Forecast, gate, encoding+aggregation, server, complete; all measured in same sequential call. Public configurations precomputed offline.',
        scheduling='Require all new experiment execution receipts complete, inspect names of other Python processes; no deliberate parallel benchmark workloads.',
        link_model='D10 four logical bits, packed one byte; 56B frame overhead;8 float32 nodes+one float32 radius downlink. Rates .1/1/10Mbps, active power .5/1/2W, loss0/5/10%, fixed radio tail0/.2/1s at.1W. Expected retransmission factor1/(1-loss); not measured handset/radio data.',code_sha=sha(Path(__file__))))
def assets(ca):
    sc,ep,mode=ca['scene'],ca['eps'],ca['mode'];wi=0 if ep==4 else 3
    if mode=='native':
        src=ROOT/'outputs/residual_native_acquisition_20261013';dd=packet(src/f'dataset_{sc}.npz');dd['name']=str(dd['name'])
        pk=packet(src/f'packets/{sc}_211_0_{wi}.npz');import residual_prior;residual_prior.install_for_scene(sc)
        net=rt.s.dp.TimePrior(dd['y'].shape[1]);net.load_state_dict(torch.load(src/f'priors/{sc}_211.pt',map_location='cpu',weights_only=True));net.eval()
    else:
        dd=p.scene_data(sc);pk=packet(HOUR/f'packets/{sc}_101_0_0_{wi}.npz');net,_,_,_=c.public_assets(sc,101,dd)
    w=dict(N=2048,eps=ep,rho=.6,alpha=0.,attack='positive');rec=p.draw_records(pk['truth'],pk['mu'],dd,w,101)
    if mode=='native':
        for k,t in np.ndindex(pk['truth'].shape[:2]):
            ix=np.argmin(abs(rec['u'][k,t,:,None]-pk['native_u'][t]),axis=-1);rec['u'][k,t]=pk['native_u'][t,ix];rec['y'][k,t]=pk['dense'][k,t,ix]
    _,fallback=fs.source(sc)
    return dd,pk,net,w,rec,fallback
def run():
    for name in ['replay','components','stress','channels','adaptive']:
        assert read(OUT/f'{name}_execution.json')['complete'],name
    other=ee['other_python_pids']();assert not other,('Concurrent Python processes',other)
    cfg=read(OUT/'cost/contract.json');rows=[];save(OUT/'cost/execution.json',dict(start=stamp(),other_python_processes=other,platform=platform.platform(),processor=platform.processor(),logical_processors=os.cpu_count(),threads=torch.get_num_threads(),pid=os.getpid()))
    for ci,ca in enumerate(cfg['cases']):
        sc,ep,mode=ca['scene'],ca['eps'],ca['mode'];dd,old,net,w,rec,fallback=assets(ca);normal=rules()[sc][str(ep)]
        frule=read(OUT/'forecast_stress/policies.json')['policies'][sc][str(ep)]
        author=read(ROOT/'outputs/residual_author_public_selection_20261013/chosen.json')['policies'][sc][str(ep)]
        methods=cfg['original_methods'] if mode=='original' else cfg['other_methods']
        def pipeline(name):
            phases={};beg=time.perf_counter();_,mu=rt.s.dp.episode(dd,net,int(old['start']));phases['forecast']=time.perf_counter()-beg
            ts=time.perf_counter()
            if mode=='fallback':mu[:,-1,-1]=dd['hi']
            flag=gate(dict(mu=mu,hi=dd['hi']));rule=frule if flag.any() else normal;R=old['rad'][:,:,0];errors=old['errors'];pv=old['pvar']
            if flag.any():
                assert flag.all();mu=persist_field(dd,int(old['start']),mu.shape);R=fallback['R'];errors=fallback['errors'];pv=fallback['pvar']
            phases['gate_context']=time.perf_counter()-ts;ts=time.perf_counter()
            if name=='PCKV-GRR+prior':
                pk=ex.encode_pckv_all(rec,mu,dd,R,w,101,centered=True)
            else:
                pk,_=p.GENERALIZED_ENCODE(rec,mu,dd,R,w,101,'comp','residual');pk.update(mu=mu,errors=errors,pvar=pv,lo=dd['lo'],hi=dd['hi'])
            phases['encoding_aggregation']=time.perf_counter()-ts;ts=time.perf_counter()
            if name in ['our','Base']:
                bb,_=rt.s.base_fit(sc,pk,ep,101);pred=bb
                if name=='our':pred=solve(sc,pk,ep,rule,bb)[0]['our']
            elif name=='GLS':pred=sv.solve_gls(sc,complete_input(sc,pk),ep,rule['GLS']['config'])[0]
            elif name=='Scalar-D10':pred=c.scalar(complete_input(sc,pk),ep,rule[name]['config'],name)[0]
            elif name=='PCKV-GRR+prior':pred=ex.decode_pckv_author(pk,mu,R,ep)
            else:pred=ex.predict_author(name,pk['counts'],mu,pk['rad'],pk['centers'],ep,list(pk['views']),errors,author[name],seed=101,times=query_times(dd,int(old['start'])))[0]
            pred=rt.bounded(pred,dict(lo=dd['lo'],hi=dd['hi']))
            phases['server']=time.perf_counter()-ts;phases['complete']=time.perf_counter()-beg;assert np.isfinite(pred).all()
            return phases
        for name in methods:pipeline(name)
        for rep in range(cfg['repetitions']):
            for name in np.random.default_rng(2026101619+ci*7+rep).permutation(methods):
                before=ee['process_memory']();ph=pipeline(name);after=ee['process_memory']()
                rows.append(dict(**ca,repeat=rep,method=name,sites=old['mu'].shape[0],windows=old['mu'].shape[1],**ph,working_set_bytes=after['working_set_bytes'],peak_process_bytes=after['process_lifetime_peak_working_set_bytes']))
        pd.DataFrame(rows).to_csv(OUT/'cost/timing_runs.csv',index=False)
        print('COST',ci+1,'/',len(cfg['cases']),ca,flush=True)
    df=pd.DataFrame(rows);summary=[]
    for key,z in df.groupby(['scene','eps','mode','method']):
        row=dict(zip(['scene','eps','mode','method'],key),runs=len(z),peak_process_bytes=int(z.peak_process_bytes.max()))
        for metric in ['forecast','gate_context','encoding_aggregation','server','complete']:
            row[metric+'_median']=float(z[metric].median());row[metric+'_p95']=float(z[metric].quantile(.95))
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'cost/timing_summary.csv',index=False)
    phone=[]
    for N in [512,2048,4096]:
      for rate in [.1,1.,10.]:
       for power in [.5,1.,2.]:
        for loss in [0.,.05,.1]:
         for tail in [0.,.2,1.]:
          up=57;down=92;active=8*(up+down)/(rate*1e6*(1-loss))
          for method in ['Base','our','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+prior']:
            phone.append(dict(N=N,method=method,rate_Mbps=rate,active_power_W=power,loss=loss,tail_seconds=tail,logical_bits=4,uplink_B=up,downlink_B=down,active_link_seconds=active,modeled_energy_J=power*active+.1*tail,aggregate_bytes=N*(up+down)/(1-loss),measured_phone=False))
    pd.DataFrame(phone).to_csv(OUT/'cost/phone_link_model.csv',index=False)
    save(OUT/'cost/complete.json',dict(complete=True,time=stamp(),timing_rows=len(rows),phone_rows=len(phone),other_python_processes_after=ee['other_python_pids'](),extra_private_uploads=0,training_in_online_time=False,physical_phone_measurements=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');a=ap.parse_args()
    if a.mode=='register':register()
    else:run()
