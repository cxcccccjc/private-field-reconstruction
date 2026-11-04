"""Prospective disjoint-time replication on existing local physical sources."""
from runtime import *
import argparse, traceback
spec=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(spec);spec.loader.exec_module(sv)
import external as ex
import residual_prior
from experiment_io import query_times

def register():
    dst=OUT/'holdout/contract.json'
    if dst.exists():return
    inv=read(OUT/'validation/holdout_inventory.json');sources={};jobs=[]
    for z in inv:
        starts=z['strictly_disjoint_context_and_target_starts']
        if not starts:continue
        # Equal source weight and at most 19 disjoint contexts/targets, chosen by chronology only.
        if len(starts)>19:starts=np.asarray(starts)[np.linspace(0,len(starts)-1,19,dtype=int)].tolist()
        key=z['dataset'];ph=z['phase'];sources[key]=dict(phase=ph,starts=starts,canonical_sha=sha(READERS[ph]/f'data/{key}.npz'))
        jobs.extend([[ph,key,se,rep,b,ep] for se in [101,211] for rep in [0,1] for b in range(len(starts)) for ep in [1.,4.]])
    save(dst,dict(registered_utc=stamp(),sources=sources,jobs=jobs,seed_root=2026101511,code_sha=sha(Path(__file__)),
        selection='Chronological evenly spaced eligible starts; target AND preceding 8-window history disjoint from all prior registered target/context spans. No outcome screening.',
        prior_exposure='Same source files were used earlier. This is newly evaluated temporal replication, not new-source or universal independent confirmation.',
        method='Frozen our-completed primary and preregistered secondary our-reselected. Same original public calibration; no holdout refitting.',
        controls=['Base','our-anchor','GLS','Scalar-D10','public','TIME-DMF','TTDI','PCKV-GRR+public-prior'],
        physical_sources=3,covered_task_families=['traffic counts','environmental temperature'],missing_families=['air pollution','CO2'],
        authors='Unchanged original source architectures, public-selected raw/calibrated context, 1500 training epochs per packet; exclusive PCKV report encoding with same events and epsilon. Task adaptations, not native published benchmarks.'))
    print('HOLDOUT REGISTERED',len(jobs),flush=True)

CACHE={}
def context(ph,key,se,b,start):
    folder=READERS[ph];ddkey=(ph,key)
    if ddkey not in CACHE:
        dd=packet(folder/f'data/{key}.npz')
        for k in ['name','dataset','hash']:dd[k]=str(dd[k])
        for k in ['te','ve','mid']:dd[k]=int(dd[k])
        CACHE[ddkey]=dd
    dd=CACHE[ddkey];modelkey=(ph,key,se)
    if modelkey not in CACHE:
        residual_prior.install_for_scene(dd['name']);net=s.dp.TimePrior(dd['y'].shape[1]);model=folder/f'models/{key}_{se}'
        net.load_state_dict(torch.load(model/'model.pt',map_location='cpu',weights_only=True));net.eval()
        CACHE[modelkey]=(net,packet(model/'calibration.npz'))
    net,cal=CACHE[modelkey];truth,mu=s.dp.episode(dd,net,start)
    return dd,dict(truth=truth,mu=mu,start=start,**cal)

def job(ca):
    ph,key,se,rep,b,eps=ca;tag=r.label(ca);dst=OUT/f'holdout/target/{tag}.json'
    if dst.exists():return
    ct=read(OUT/'holdout/contract.json');assert ct['code_sha']==sha(Path(__file__))
    start=ct['sources'][key]['starts'][b];dd,ctx=context(ph,key,se,b,start);sc=dd['name']
    es,cs,fs=[int(x) for x in np.random.SeedSequence([ct['seed_root'],list(ct['sources']).index(key),se,rep,b,int(eps)]).generate_state(3)]
    world=dict(N=2048,rho=.6,alpha=0.,eps=eps,attack='positive');rec=p.draw_records(ctx['truth'],ctx['mu'],dd,world,es)
    pk,_=p.GENERALIZED_ENCODE(rec,ctx['mu'],dd,ctx['R'],world,cs,'comp','residual')
    pk.update({k:ctx[k] for k in ['mu','errors','pvar','lo','hi','std','start']});z=clean_input(pk)
    pol=read(OUT/'policies.json')['policies'][ph][key][str(eps)];ap=read(READERS[ph]/'policies.json')['policies'][key][str(eps)]
    beg=time.perf_counter();preds={'public':bounded(pk['mu'],z)};diags={};cache={}
    preds['Base'],diags['Base']=s.base_fit(sc,pk,eps,fs)
    def get(name,cfg):
        ck=name+':'+cfg['id']
        if ck not in cache:cache[ck],diags[ck]=sv.fit(sc,z,eps,name,cfg)
        return cache[ck]
    for var,k in [('our-completed','primary'),('our-reselected','reselected')]:
        rule=pol[k];aux=get(rule['partner'],rule['config']);preds[var+'-auxiliary']=aux;preds[var]=mix(preds['Base'],aux,rule['weight'],z)
    old=inherited(ph,key,eps);aux,diags['old-anchor']=core.fit(z,sc,eps,old['inherited'],strength=.25,hard=False)
    preds['our-anchor']=mix(preds['Base'],aux,old['weight'],z)
    preds['GLS']=get('GLS',pol['GLS']['config'])
    scalar,diag=c.scalar(z,eps,pol['Scalar-D10']['config'],'Scalar-D10');preds['Scalar-D10']=bounded(scalar,z)
    if ap['PCKV']['cells']==4:
        pc=s.d.encode(rec,ctx['mu'],ctx['R'],eps,cs,bins=4);preds['PCKV-GRR+public-prior']=ex.pckv4(pc,ctx['mu'],ctx['R'],eps)
    else:
        pc=ex.encode_pckv_all(rec,ctx['mu'],dd,ctx['R'],world,cs,centered=True);preds['PCKV-GRR+public-prior']=ex.decode_pckv_author(pc,ctx['mu'],ctx['R'],eps)
    for name in ['TIME-DMF','TTDI']:
        preds[name],diags[name]=ex.predict_author(name,pk['counts'],pk['mu'],pk['rad'],pk['centers'],eps,list(pk['views']),pk['errors'],ap[name],seed=fs,times=query_times(dd,start))
    preds={n:bounded(v,z) for n,v in preds.items()}
    assert all(np.isfinite(v).all() for v in preds.values())
    arrays(OUT/f'holdout/packets/{tag}.npz',**pk)
    arrays(dst.with_suffix('.npz'),truth=ctx['truth'],**preds)
    save(dst,dict(case=ca,start=start,metrics={n:metrics(v,ctx['truth'],pk['std']) for n,v in preds.items()},diagnostics=diags,seconds=time.perf_counter()-beg,policy_sha=sha(OUT/'policies.json'),input_range_saturation=float(np.mean(abs(ctx['truth']-ctx['mu'])>ctx['R'][...,None]))))

def worker(chunk,chunks):
    assert (OUT/'policies.json').exists();ct=read(OUT/'holdout/contract.json');errors=[];beg=time.perf_counter()
    for i,ca in enumerate(ct['jobs'][chunk::chunks]):
        try:job(ca)
        except Exception as exc:errors.append(dict(case=ca,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
        if (i+1)%5==0:print('HOLDOUT',chunk,i+1,'/',len(ct['jobs'][chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(OUT/f'holdout/worker_{chunk}.json',dict(errors=errors,complete=not errors,seconds=time.perf_counter()-beg));assert not errors

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=8);a=ap.parse_args()
    if a.mode=='register':register()
    else:worker(a.chunk,a.chunks)
