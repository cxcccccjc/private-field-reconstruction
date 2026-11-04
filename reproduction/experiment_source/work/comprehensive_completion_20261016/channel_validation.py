"""Previously unused measurement channels in local sources: no new-site claim."""
from completion_env import *
import argparse,traceback,zipfile,io
import external as ex
from experiment_io import query_times
SOURCES={
 'italy_co':dict(scene='beijing',raw='outputs/reviewer_completion_20261015/external/raw/air_italy.zip',field='CO(GT)',bounds=[0,50],unit='mg/m3',role='Different pollutant at the already studied Italian site'),
 'bedroom_co2':dict(scene='occupancy',raw='outputs/constraint_repair_20261015/fresh/raw/indoor_co2.zip',field='CO2_Habitacion_Sensor',bounds=[0,10000],unit='ppm',role='Different room in the already studied SML2010 house'),
 'indoor_temperature':dict(scene='beijing',raw='outputs/constraint_repair_20261015/fresh/raw/outdoor_temperature.zip',field='T1',bounds=[-80,80],unit='C',role='Indoor room sensor in the already studied Appliances building')}
CACHE={}

def register():
    dst=OUT/'channels/contract.json'
    if dst.exists():return
    save(dst,dict(time=stamp(),sources=SOURCES,predictors=[101,211],reports=[0,1],budgets=[1.,4.],steps=500,
        target='Up to20 chronological disjoint target/history spans, last30%; target+preceding8-window history disjoint across target blocks. Public first50% train,50-60% error calibration,60-70% policy selection.',
        source_scope='Frozen-rule previously unused channel/room validation using existing local files. Related co-located channels and source environments already exposed. Not independent new-environment confirmation.',
        inherited_rule='Original-scene final auxiliary family/configuration transferred without seven-family reselection. Refit public fusion weight. GLS/Scalar original grids selected independently, TIME-DMF/TTDI raw/calibrated public bases, PCKV4/7. Calibrate both neural and persistence modes before targets.',
        fixed_before_outcomes=True,raw_hashes={k:sha(ROOT/v['raw']) for k,v in SOURCES.items()},code_sha=sha(Path(__file__))))

def parse(key):
    meta=SOURCES[key]
    with zipfile.ZipFile(ROOT/meta['raw']) as z:
        if key=='italy_co':
            df=pd.read_csv(io.BytesIO(z.read('AirQualityUCI.csv')),sep=';',decimal=',')
            ix=pd.to_datetime(df.Date.astype(str)+' '+df.Time.astype(str),format='%d/%m/%Y %H.%M.%S',errors='coerce')
        elif key=='bedroom_co2':
            fs=[]
            for name in sorted(z.namelist()):
                if not name.endswith('.txt'):continue
                s=z.read(name).decode('utf8');cols=[v.split(':',1)[1] for v in s.splitlines()[0].lstrip('#').split()]
                fs.append(pd.read_csv(io.StringIO(s),sep=r'\s+',comment='#',header=None,names=cols))
            df=pd.concat(fs,ignore_index=True);ix=pd.to_datetime(df.Date+' '+df.Time,format='%d/%m/%Y %H:%M',errors='coerce')
        else:
            name=next(n for n in z.namelist() if n.lower().endswith('.csv'))
            df=pd.read_csv(io.BytesIO(z.read(name)));ix=pd.to_datetime(df.date,errors='coerce')
        vals=pd.to_numeric(df[meta['field']],errors='coerce').to_numpy(float,copy=True)
    if key=='italy_co':vals[vals==-200]=np.nan
    frame=pd.DataFrame({'ts':ix,'v':vals}).dropna(subset=['ts']).groupby('ts',sort=True).v.mean();times=pd.DatetimeIndex(frame.index)
    ts=np.asarray(times.astype('datetime64[s]').astype('int64'));values=frame.to_numpy()[:,None];cad=float(np.median(np.diff(ts)))
    n=len(values)//8;tw=ts[:n*8].reshape(n,8);y=values[:n*8].reshape(n,8,1).transpose(0,2,1)
    good=np.isfinite(y).all((1,2))&np.all((np.diff(tw)>0)&(np.diff(tw)<=2*cad),axis=1)
    hour=times.hour+times.minute/60;day=times.dayofweek
    cc=np.stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),np.sin(2*np.pi*day/7),np.cos(2*np.pi*day/7)],axis=1)
    y=y[good];cal=cc[:8*n].reshape(n,8,4).mean(1)[good];tt=tw[good,0];nn=len(y);te=int(.5*nn);ve=int(.7*nn);mid=(te+ve)//2
    mean=y[:te].mean((0,2));std=np.maximum(y[:te].std((0,2)),1e-3);gap=max(1.,float(np.median(np.diff(tt))))
    def select(low,high,limit,stride):
        ss=[]
        for st in range(low,high-7):
            if st<8 or np.max(np.diff(tt[st-8:st+8]))>4*gap:continue
            if not ss or st>=ss[-1]+stride:ss.append(st)
        if len(ss)>limit:ss=np.asarray(ss)[np.linspace(0,len(ss)-1,limit,dtype=int)].tolist()
        return ss
    starts=dict(error=select(te+8,mid,25,8),public=select(mid+8,ve,8,8),target=select(ve+8,nn,20,16))
    assert min(len(v) for v in starts.values())>=2,(key,starts)
    dd=dict(name=np.array(meta['scene']),dataset=np.array(key),y=(y-mean[None,:,None])/std[None,:,None],cal=cal,ts=tt,
        dt=np.log1p(np.maximum(np.r_[1,np.diff(tt)/gap],0)),mean=mean,std=std,cadence=cad,duration=((tw[:,-1]-tw[:,0])/cad)[good],
        te=te,ve=ve,mid=mid,lo=(meta['bounds'][0]-mean)/std,hi=(meta['bounds'][1]-mean)/std,hash=np.array(sha(ROOT/meta['raw'])))
    arrays(OUT/f'channels/data/{key}.npz',**dd)
    save(OUT/f'channels/data/{key}.json',dict(source=meta,starts=starts,valid_windows=nn,train_windows=te,code_sha=sha(Path(__file__)),
        value_based_selection=False,held_channel_not_held_environment=True))

def load(key):
    if key not in CACHE:
        dd=packet(OUT/f'channels/data/{key}.npz')
        for k in ['name','dataset','hash']:dd[k]=str(dd[k])
        for k in ['te','ve','mid']:dd[k]=int(dd[k])
        CACHE[key]=dd
    return CACHE[key]

def train(ca):
    key,se=ca;dst=OUT/f'channels/models/{key}_{se}/complete.json'
    if dst.exists():return
    dd=load(key);meta=read(OUT/f'channels/data/{key}.json');import residual_prior
    residual_prior.install_for_scene(dd['name']);beg=time.perf_counter()
    net,_,_,info=rt.s.dp.train(dict(dd,ve=dd['mid']),seed=se,steps=500)
    dst.parent.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),dst.parent/'model.pt')
    errs=[];pers=[]
    for st in meta['starts']['error']:
        tr,mu=rt.s.dp.episode(dd,net,st);errs.append(tr-mu);pers.append(tr-persist_field(dd,st,tr.shape))
    for mode,ee in [('normal',errs),('fallback',pers)]:
        er=np.asarray(ee);arrays(dst.parent/f'{mode}.npz',errors=er,R=np.maximum(.15,np.quantile(abs(er),.9,axis=(0,3))),pvar=np.maximum(.03,np.mean(er**2,axis=(0,3))))
    for b,st in enumerate(meta['starts']['public']):
        tr,mu=rt.s.dp.episode(dd,net,st);arrays(OUT/f'channels/public_contexts/{key}_{se}_{b}.npz',truth=tr,mu=mu,start=st)
    save(dst,dict(steps=500,seconds=time.perf_counter()-beg,train_info=info,targets_not_predicted=True))

def public_cases():return [[k,se,b,ep,mode] for k in SOURCES for se in [101,211] for b in range(len(read(OUT/f'channels/data/{k}.json')['starts']['public'])) for ep in [1.,4.] for mode in ['normal','fallback']]

def make_inputs(ca,phase):
    key,se,b,ep,mode=ca;dd=load(key);ctx=packet(OUT/f'channels/{phase}_contexts/{key}_{se}_{b}.npz');cal=packet(OUT/f'channels/models/{key}_{se}/{mode}.npz')
    mu=ctx['mu'] if mode=='normal' else persist_field(dd,int(ctx['start']),ctx['mu'].shape)
    es,cs,fs=[int(v) for v in np.random.SeedSequence([2026101603,list(SOURCES).index(key),se,b,int(ep),0 if phase=='public' else 1]).generate_state(3)]
    w=dict(N=2048,rho=.6,alpha=0.,eps=ep,attack='positive');rec=p.draw_records(ctx['truth'],ctx['mu'],dd,w,es)
    pk,off=p.GENERALIZED_ENCODE(rec,mu,dd,cal['R'],w,cs,'comp','residual')
    pk.update(mu=mu,errors=cal['errors'],pvar=cal['pvar'],lo=dd['lo'],hi=dd['hi'],std=dd['std'],start=ctx['start'])
    return dd,pk,ctx['truth'],rec,w,cs,fs,off

def public(ca):
    dst=OUT/f'channels/public/{r.label(ca)}.json'
    if dst.exists():return
    key,se,b,ep,mode=ca;dd,pk,tr,rec,w,cs,fs,_=make_inputs(ca,'public');sc=dd['name'];z=complete_input(sc,pk);t0=time.perf_counter()
    vals={'truth':tr};diags={};vals['Base'],diags['Base']=rt.s.base_fit(sc,pk,ep,fs);pp=rules()[sc][str(ep)]['primary']
    vals['Auxiliary'],diags['Auxiliary']=sv.fit(sc,z,ep,pp['partner'],pp['config'])
    for cf in c.candidates(sc,'GLS'):
        name='GLS:'+cf['id'];vals[name],diags[name]=sv.solve_gls(sc,z,ep,cf)
    for cf in c.candidates(sc,'Scalar-D10'):
        vv,_=c.scalar(z,ep,cf,'Scalar-D10');vals['Scalar:'+cf['id']]=rt.bounded(vv,z)
    grids={}
    for name in ['TIME-DMF','TTDI']:
        grids[name]=ex.author_configs(sc,ep,name)
        for cf in grids[name]:
            vv,_=ex.predict_author(name,pk['counts'],pk['mu'],pk['rad'],pk['centers'],ep,list(pk['views']),pk['errors'],cf,seed=fs,times=query_times(dd,int(pk['start'])))
            vals[name+':'+cf['id']]=rt.bounded(vv,z)
    pc=rt.s.d.encode(rec,pk['mu'],pk['rad'][:,:,0],ep,cs,bins=4);vals['PCKV4']=rt.bounded(ex.pckv4(pc,pk['mu'],pk['rad'][:,:,0],ep),z)
    pc=ex.encode_pckv_all(rec,pk['mu'],dd,pk['rad'][:,:,0],w,cs,centered=True);vals['PCKV7']=rt.bounded(ex.decode_pckv_author(pc,pk['mu'],pk['rad'][:,:,0],ep),z)
    arrays(dst.with_suffix('.npz'),**vals);arrays(OUT/f'channels/public_packets/{r.label(ca)}.npz',**pk)
    save(dst,dict(case=ca,metrics={n:metrics(v,tr) for n,v in vals.items() if n!='truth'},diagnostics=diags,author_grids=grids,seconds=time.perf_counter()-t0))

def select():
    pol={};cases=public_cases()
    for key,meta in SOURCES.items():
        pol[key]={}
        for ep in [1.,4.]:
            pol[key][str(ep)]={}
            for mode in ['normal','fallback']:
                cs=[ca for ca in cases if ca[0]==key and ca[3]==ep and ca[-1]==mode];vs=[packet(OUT/f'channels/public/{r.label(ca)}.npz') for ca in cs];raw=[read(OUT/f'channels/public/{r.label(ca)}.json') for ca in cs]
                z=copy.deepcopy(rules()[meta['scene']][str(ep)]);z['primary'].update(rt.choose_weight([v['Base'] for v in vs],[v['Auxiliary'] for v in vs],[v['truth'] for v in vs]))
                for name,pre in [('GLS','GLS:'),('Scalar-D10','Scalar:')]:
                    cf=min(c.candidates(meta['scene'],name),key=lambda cf:(np.mean([rr['metrics'][pre+cf['id']]['rmse'] for rr in raw]),cf['id']));z[name]=dict(config=cf)
                for name in ['TIME-DMF','TTDI']:
                    z[name]=min(raw[0]['author_grids'][name],key=lambda cf:(np.mean([rr['metrics'][name+':'+cf['id']]['rmse'] for rr in raw]),cf['id']))
                z['PCKV']=min([4,7],key=lambda k:np.mean([rr['metrics']['PCKV'+str(k)]['rmse'] for rr in raw]));pol[key][str(ep)][mode]=z
    save(OUT/'channels/policies.json',dict(time=stamp(),policies=pol,public_only=True))

def target_contexts():
    assert (OUT/'channels/policies.json').exists();import residual_prior
    for key in SOURCES:
        dd=load(key);meta=read(OUT/f'channels/data/{key}.json');residual_prior.install_for_scene(dd['name'])
        for se in [101,211]:
            net=rt.s.dp.TimePrior(1);net.load_state_dict(torch.load(OUT/f'channels/models/{key}_{se}/model.pt',map_location='cpu',weights_only=True));net.eval()
            for b,st in enumerate(meta['starts']['target']):
                path=OUT/f'channels/target_contexts/{key}_{se}_{b}.npz'
                if path.exists():continue
                tr,mu=rt.s.dp.episode(dd,net,st);arrays(path,truth=tr,mu=mu,start=st)

def targets():return [[k,se,rep,b,ep] for k in SOURCES for se in [101,211] for rep in [0,1] for b in range(len(read(OUT/f'channels/data/{k}.json')['starts']['target'])) for ep in [1.,4.]]

def target(ca):
    dst=OUT/f'channels/target/{r.label(ca)}.json'
    if dst.exists():return
    key,se,rep,b,ep=ca;dd=load(key);ctx=packet(OUT/f'channels/target_contexts/{key}_{se}_{b}.npz');sc=dd['name']
    assert ctx['mu'].shape[0]==1
    flag=bool(gate(dict(mu=ctx['mu'],hi=dd['hi'])).any());mode='fallback' if flag else 'normal';cal=packet(OUT/f'channels/models/{key}_{se}/{mode}.npz')
    mu=ctx['mu'] if not flag else persist_field(dd,int(ctx['start']),ctx['mu'].shape)
    es,cs,fs=[int(v) for v in np.random.SeedSequence([2026101603,list(SOURCES).index(key),se,rep,b,int(ep),2]).generate_state(3)]
    w=dict(N=2048,rho=.6,alpha=0.,eps=ep,attack='positive');rec=p.draw_records(ctx['truth'],ctx['mu'],dd,w,es)
    pk,off=p.GENERALIZED_ENCODE(rec,mu,dd,cal['R'],w,cs,'comp','residual');pk.update(mu=mu,errors=cal['errors'],pvar=cal['pvar'],lo=dd['lo'],hi=dd['hi'],std=dd['std'])
    rule=read(OUT/'channels/policies.json')['policies'][key][str(ep)][mode];beg=time.perf_counter();base,bd=rt.s.base_fit(sc,pk,ep,fs)
    preds,diag=solve(sc,pk,ep,rule,base,controls=True)
    for name in ['TIME-DMF','TTDI']:
        vv,_=ex.predict_author(name,pk['counts'],pk['mu'],pk['rad'],pk['centers'],ep,list(pk['views']),pk['errors'],rule[name],seed=fs,times=query_times(dd,int(ctx['start'])))
        preds[name]=rt.bounded(vv,pk)
    if rule['PCKV']==4:
        pc=rt.s.d.encode(rec,mu,pk['rad'][:,:,0],ep,cs,bins=4);pred=ex.pckv4(pc,mu,pk['rad'][:,:,0],ep)
    else:
        pc=ex.encode_pckv_all(rec,mu,dd,pk['rad'][:,:,0],w,cs,centered=True);pred=ex.decode_pckv_author(pc,mu,pk['rad'][:,:,0],ep)
    preds['PCKV-GRR+prior']=rt.bounded(pred,pk);preds['Public persistence']=rt.bounded(persist_field(dd,int(ctx['start']),mu.shape),pk);preds['Public forecast']=mu
    arrays(dst.with_suffix('.npz'),truth=ctx['truth'],**preds);arrays(OUT/f'channels/packets/{r.label(ca)}.npz',**pk)
    save(dst,dict(case=ca,source_role=SOURCES[key]['role'],mode=mode,gate_fired=flag,metrics={n:metrics(v,ctx['truth'],dd['std']) for n,v in preds.items()},diagnostics=diag,base_diagnostic=bd,
        saturation=float(off['saturated_events'].sum()/max(1,off['active_events'].sum())),seconds=time.perf_counter()-beg,policy_sha=sha(OUT/'channels/policies.json')))

def worker(phase,chunk,chunks):
    jobs=public_cases() if phase=='public' else (targets() if phase=='target' else [[k,s] for k in SOURCES for s in [101,211]])
    fn={'public':public,'target':target,'train':train}[phase];errs=[];beg=time.perf_counter()
    for i,ca in enumerate(jobs[chunk::chunks]):
        try:fn(ca)
        except Exception as exc:errs.append(dict(case=ca,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errs[-1],flush=True)
        print('CHANNEL',phase,chunk,i+1,'/',len(jobs[chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(OUT/f'workers/channels_{phase}_{chunk}.json',dict(complete=not errs,errors=errs,seconds=time.perf_counter()-beg));assert not errs

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=8);a=ap.parse_args()
    if a.mode=='prepare':
        register()
        for k in SOURCES:
            if not (OUT/f'channels/data/{k}.npz').exists():parse(k)
    elif a.mode=='select':select()
    elif a.mode=='contexts':target_contexts()
    else:worker(a.mode,a.chunk,a.chunks)
