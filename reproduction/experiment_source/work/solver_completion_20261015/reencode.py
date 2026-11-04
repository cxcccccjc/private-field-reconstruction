"""Conditional public-persistence context with matched re-encoding of all controls."""
from runtime import *
import argparse,traceback
import external as ex
from experiment_io import query_times
sp=importlib.util.spec_from_file_location('completed_solver',Path(__file__).with_name('solver.py'))
sv=importlib.util.module_from_spec(sp);sp.loader.exec_module(sv)
DEST=OUT/'reencoding';KEYS=['indoor_co2','outdoor_temperature'];CACHE={}

def load(key):
    if key not in CACHE:
        dd=packet(READERS['fresh']/f'data/{key}.npz')
        for k in ['name','dataset','hash']:dd[k]=str(dd[k])
        for k in ['te','ve','mid']:dd[k]=int(dd[k])
        meta=read(READERS['fresh']/f'data/{key}.json');errors=[]
        for start in meta['starts']['error']:
            mu=np.broadcast_to(dd['y'][start-1,:,-1][:,None,None],(dd['y'].shape[1],8,8)).copy()
            errors.append(dd['y'][start:start+8].transpose(1,0,2)-mu)
        err=np.asarray(errors);R=np.maximum(.15,np.quantile(abs(err),.9,axis=(0,3)));pv=np.maximum(.03,np.mean(err**2,axis=(0,3)))
        CACHE[key]=(dd,dict(errors=err,R=R,pvar=pv))
    return CACHE[key]

def register():
    dst=DEST/'contract.json'
    if dst.exists():return
    public=[ca for ca in public_cases('fresh') if ca[0] in KEYS];targets=[]
    for folder in ['fresh','holdout']:
        for path in sorted((OUT/'guard'/folder).glob('*.json')):
            z=read(path)
            if z['tripped_sites']:
                assert z['meta']['dataset'] in KEYS and z['site_episodes']==1
                targets.append(dict(folder=folder,case=z['case'][1:],phase=z['case'][0],old_tag=path.stem))
    save(dst,dict(time=stamp(),code_sha=sha(Path(__file__)),public_cases=public,target_jobs=targets,
        rule='If an original public full-episode forecast touches its original upper physical limit, replace that public rollout by the last public value, and use the same existing range/variance formulas applied to persistence errors in the original preceding error-calibration split. Otherwise preserve the primary completed rule exactly.',
        scope='Follow-up development on the known clipped-rollout inputs. Both old regression and the just-completed temporal replication have now been inspected. No independent-confirmation claim for this encoder repair.',
        public_fit='Prepare fallback-mode public reports for all preceding public episodes of the affected sources. Preserve the primary auxiliary family and non-GLS configuration. GLS and Scalar control reselect their original grids; TIME-DMF/TTDI choose raw/calibrated public bases with frozen author architecture and 1500 epochs. Original mixture ridge rule refitted using fallback public outputs.',
        controls=['Base','selected auxiliary','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+public-prior','public persistence'],
        fairness='Underlying events and all random seeds are recovered from the old protocol. Re-encoding with the old context must reproduce its exact D10 counts before any new context is used. Every context-dependent comparator is recomputed on the new reports or its exclusive new encoding.',
        nontripped='All unaffected inputs reuse their original predictions; no source/outcome-dependent change is made on an untripped episode.',
        privacy='Only public context changes; one report per event at the same epsilon. Persistence errors and radius use only preceding public calibration. No current target amplitude enters the context.'))
    print('REENCODING REGISTERED',len(public),'public,',len(targets),'flagged inputs',flush=True)

def inputs(case,kind,job=None):
    key,se,rep,b,eps=case;dd,cal=load(key)
    if kind=='public':old,_,truth=get_public('fresh',case);es=int(old['event_seed']);cs=int(old['codec_seed']);fs=int(old['fit_seed'])
    elif job['folder']=='fresh':old,_,truth,_,_=get_target('fresh',case);es=int(old['event_seed']);cs=int(old['codec_seed']);fs=int(old['fit_seed'])
    else:
        old=packet(OUT/f'holdout/packets/{job["old_tag"]}.npz');v=packet(OUT/f'holdout/target/{job["old_tag"]}.npz');truth=v['truth']
        ct=read(OUT/'holdout/contract.json');es,cs,fs=[int(x) for x in np.random.SeedSequence([ct['seed_root'],list(ct['sources']).index(key),se,rep,b,int(eps)]).generate_state(3)]
    start=int(old['start']);world=dict(N=int(old['ng'].sum()),rho=.6,alpha=0.,eps=eps,attack='positive')
    rec=p.draw_records(truth,old['mu'],dd,world,es)
    check,_=p.GENERALIZED_ENCODE(rec,old['mu'],dd,old['rad'][:,:,0],world,cs,'comp','residual')
    assert np.array_equal(check['counts'],old['counts']),('Old encoding mismatch',kind,case)
    mu=np.broadcast_to(dd['y'][start-1,:,-1][:,None,None],old['mu'].shape).copy()
    pk,_=p.GENERALIZED_ENCODE(rec,mu,dd,cal['R'],world,cs,'comp','residual')
    pk.update(mu=mu,errors=cal['errors'],pvar=cal['pvar'],lo=dd['lo'],hi=dd['hi'],std=dd['std'],start=np.asarray(start),event_seed=np.asarray(es),codec_seed=np.asarray(cs),fit_seed=np.asarray(fs))
    return dd,pk,truth,rec,world,cs,fs

def public(case):
    tag=r.label(case);dst=DEST/f'public/{tag}.json'
    if dst.exists():return
    dd,pk,y,rec,w,cs,fs=inputs(case,'public');sc=dd['name'];ep=float(case[-1]);z=clean_input(pk);t0=time.perf_counter()
    vals={'truth':y,'public':pk['mu']};diag={};vals['Base'],diag['Base']=s.base_fit(sc,pk,ep,fs)
    old=read(OUT/'policies.json')['policies']['fresh'][case[0]][str(ep)]['primary'];rules={}
    for method,prefix in [('GLS','GLS:'),('Scalar-D10','Scalar:')]:
        for cfg in c.candidates(sc,method):
            if method=='GLS':pred,dg=sv.solve_gls(sc,z,ep,cfg)
            else:pred,dg=c.scalar(z,ep,cfg,method);pred=bounded(pred,z)
            vals[prefix+cfg['id']]=pred;diag[prefix+cfg['id']]=dg
    if old['partner']!='GLS':vals['auxiliary'],diag['auxiliary']=sv.fit(sc,z,ep,old['partner'],old['config'])
    for method in ['TIME-DMF','TTDI']:
        rules[method]=ex.author_configs(sc,ep,method)
        for cf in rules[method]:
            vn=method+':'+cf['id'];vals[vn],diag[vn]=ex.predict_author(method,pk['counts'],pk['mu'],pk['rad'],pk['centers'],ep,list(pk['views']),pk['errors'],cf,seed=fs,times=query_times(dd,int(pk['start'])))
            vals[vn]=bounded(vals[vn],z)
    pc=s.d.encode(rec,pk['mu'],pk['rad'][:,:,0],ep,cs,bins=4);vals['PCKV4']=bounded(ex.pckv4(pc,pk['mu'],pk['rad'][:,:,0],ep),z)
    pc=ex.encode_pckv_all(rec,pk['mu'],dd,pk['rad'][:,:,0],w,cs,centered=True);vals['PCKV7']=bounded(ex.decode_pckv_author(pc,pk['mu'],pk['rad'][:,:,0],ep),z)
    arrays(dst.with_suffix('.npz'),**vals);arrays(DEST/f'public_packets/{tag}.npz',**pk)
    save(dst,dict(case=case,metrics={n:metrics(v,y,pk['std']) for n,v in vals.items() if n!='truth'},diagnostics=diag,author_rules=rules,seconds=time.perf_counter()-t0,old_counts_reproduced=True))

def select():
    dst=DEST/'policies.json'
    if dst.exists():return
    ct=read(DEST/'contract.json');assert ct['code_sha']==sha(Path(__file__));pol={}
    for key in KEYS:
        pol[key]={};sc=scene('fresh',key)
        for ep in [1.,4.]:
            cs=[ca for ca in ct['public_cases'] if ca[0]==key and ca[-1]==ep];vs=[packet(DEST/f'public/{r.label(ca)}.npz') for ca in cs];raw=[read(DEST/f'public/{r.label(ca)}.json') for ca in cs];z={}
            for method,pre in [('GLS','GLS:'),('Scalar-D10','Scalar:')]:
                cf=min(c.candidates(sc,method),key=lambda cf:(np.mean([r['metrics'][pre+cf['id']]['rmse'] for r in raw]),cf['id']));z[method]=cf
            old=read(OUT/'policies.json')['policies']['fresh'][key][str(ep)]['primary'];aux='GLS:'+z['GLS']['id'] if old['partner']=='GLS' else 'auxiliary'
            cfg=z['GLS'] if old['partner']=='GLS' else old['config'];z['our']=dict(partner=old['partner'],config=cfg,**choose_weight([v['Base'] for v in vs],[v[aux] for v in vs],[v['truth'] for v in vs]))
            for name in ['TIME-DMF','TTDI']:
                z[name]=min(raw[0]['author_rules'][name],key=lambda cf:(np.mean([v['metrics'][name+':'+cf['id']]['rmse'] for v in raw]),cf['id']))
            z['PCKV']=min([4,7],key=lambda k:np.mean([v['metrics']['PCKV'+str(k)]['rmse'] for v in raw]));pol[key][str(ep)]=z
    save(dst,dict(frozen_utc=stamp(),code_sha=sha(Path(__file__)),policies=pol));print('REENCODING POLICY FROZEN',flush=True)

def target(job):
    case=job['case'];tag=job['folder']+'_'+r.label(case);dst=DEST/f'target/{tag}.json'
    if dst.exists():return
    dd,pk,y,rec,w,cs,fs=inputs(case,'target',job);sc=dd['name'];ep=float(case[-1]);z=clean_input(pk)
    po=read(DEST/'policies.json')['policies'][case[0]][str(ep)];preds={'public persistence':pk['mu']};diags={};cache={}
    preds['Base'],diags['Base']=s.base_fit(sc,pk,ep,fs)
    def get(name,cf):
        k=name+':'+cf['id']
        if k not in cache:cache[k],diags[k]=sv.fit(sc,z,ep,name,cf)
        return cache[k]
    aux=get(po['our']['partner'],po['our']['config']);preds['selected auxiliary']=aux;preds['our-fallback']=mix(preds['Base'],aux,po['our']['weight'],z)
    preds['GLS']=get('GLS',po['GLS']);preds['Scalar-D10'],_=c.scalar(z,ep,po['Scalar-D10'],'Scalar-D10')
    for name in ['TIME-DMF','TTDI']:
        preds[name],diags[name]=ex.predict_author(name,pk['counts'],pk['mu'],pk['rad'],pk['centers'],ep,list(pk['views']),pk['errors'],po[name],seed=fs,times=query_times(dd,int(pk['start'])))
    if po['PCKV']==4:
        pc=s.d.encode(rec,pk['mu'],pk['rad'][:,:,0],ep,cs,bins=4);preds['PCKV-GRR+public-prior']=ex.pckv4(pc,pk['mu'],pk['rad'][:,:,0],ep)
    else:
        pc=ex.encode_pckv_all(rec,pk['mu'],dd,pk['rad'][:,:,0],w,cs,centered=True);preds['PCKV-GRR+public-prior']=ex.decode_pckv_author(pc,pk['mu'],pk['rad'][:,:,0],ep)
    preds={n:bounded(a,z) for n,a in preds.items()};assert all(np.isfinite(a).all() for a in preds.values())
    arrays(dst.with_suffix('.npz'),truth=y,**preds);arrays(DEST/f'target_packets/{tag}.npz',**pk)
    save(dst,dict(job=job,case=case,eps=ep,metrics={n:metrics(a,y,pk['std']) for n,a in preds.items()},diagnostics=diags,old_counts_reproduced=True,policy_sha=sha(DEST/'policies.json'),field_node_saturation=float(np.mean(abs(y-pk['mu'])>pk['rad'][:,:,0,None]))))

def worker(phase,chunk,chunks):
    ct=read(DEST/'contract.json');assert ct['code_sha']==sha(Path(__file__))
    jobs=ct['public_cases'] if phase=='public' else ct['target_jobs'];errs=[];beg=time.perf_counter()
    for i,ca in enumerate(jobs[chunk::chunks]):
        try:(public if phase=='public' else target)(ca)
        except Exception as exc:errs.append(dict(job=ca,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errs[-1],flush=True)
        print('REENCODE',phase,chunk,i+1,'/',len(jobs[chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(DEST/f'{phase}_worker_{chunk}.json',dict(cases=len(jobs[chunk::chunks]),errors=errs,complete=not errs));assert not errs

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=12);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select()
    else:worker(a.mode,a.chunk,a.chunks)
