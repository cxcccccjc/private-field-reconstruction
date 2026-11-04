from fresh_runtime import *
import zipfile, io, argparse

def calendar(index):
    hour=index.hour+index.minute/60.;day=index.dayofweek
    return np.stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),np.sin(2*np.pi*day/7),np.cos(2*np.pi*day/7)],axis=1)

def prepare():
    cfg=read(OUT/'contract.json')
    for key,meta in cfg['datasets'].items():
        dest=OUT/f'external/data/{key}.npz'
        if dest.exists():continue
        src=OUT/f'raw/{key}.zip'
        with zipfile.ZipFile(src) as z:
            if key=='bike':
                df=pd.read_csv(io.BytesIO(z.read('hour.csv')))
                ix=pd.to_datetime(df['dteday'])+pd.to_timedelta(df['hr'],unit='h')
                val=pd.to_numeric(df['cnt'],errors='coerce').to_numpy(float)
            elif key=='outdoor_temperature':
                name=next(n for n in z.namelist() if n.lower().endswith('.csv'))
                df=pd.read_csv(io.BytesIO(z.read(name)))
                ix=pd.to_datetime(df['date'],errors='coerce')
                val=pd.to_numeric(df['T6'],errors='coerce').to_numpy(float)
            else:
                frames=[]
                for name in sorted(z.namelist()):
                    if not name.endswith('.txt'):continue
                    content=z.read(name).decode('utf8');names=[v.split(':',1)[1] for v in content.splitlines()[0].lstrip('#').split()]
                    frames.append(pd.read_csv(io.StringIO(content),sep=r'\s+',comment='#',header=None,names=names))
                df=pd.concat(frames,ignore_index=True)
                ix=pd.to_datetime(df['Date']+' '+df['Time'],format='%d/%m/%Y %H:%M',errors='coerce')
                val=pd.to_numeric(df['CO2_Comedor_Sensor'],errors='coerce').to_numpy(float)
        val=val.copy()
        if meta['missing_value'] is not None:val[val==meta['missing_value']]=np.nan
        frame=pd.DataFrame({'ts':ix,'v':val}).dropna(subset=['ts']).groupby('ts',sort=True)['v'].mean()
        times=pd.DatetimeIndex(frame.index);values=frame.to_numpy()[:,None]
        ts=np.asarray(times.astype('datetime64[s]').astype('int64'));cad=float(np.median(np.diff(ts)))
        n=len(values)//8;tw=ts[:8*n].reshape(n,8);y=values[:8*n].reshape(n,8,1).transpose(0,2,1)
        good=np.isfinite(y).all((1,2))&np.all((np.diff(tw)>0)&(np.diff(tw)<=2*cad),axis=1)
        y=y[good];cal=calendar(times)[:8*n].reshape(n,8,4).mean(1)[good];starts=tw[good,0]
        duration=((tw[:,-1]-tw[:,0])/cad)[good];nn=len(y);te=int(.5*nn);ve=int(.7*nn);mid=(te+ve)//2
        mean=y[:te].mean((0,2));std=np.maximum(y[:te].std((0,2)),1e-3)
        gap=max(1.,float(np.median(np.diff(starts))));dt=np.log1p(np.maximum(np.r_[1,np.diff(starts)/gap],0))
        out=dict(name=np.array(meta['source_scene']),dataset=np.array(key),y=(y-mean[None,:,None])/std[None,:,None],
            cal=cal,ts=starts,dt=dt,mean=mean,std=std,cadence=cad,duration=duration,te=te,ve=ve,mid=mid,
            lo=(meta['physical_bounds'][0]-mean)/std,hi=(meta['physical_bounds'][1]-mean)/std,
            raw_window_starts=np.flatnonzero(good)*8,hash=np.array(sha(src)))
        def select(low,high,limit):
            candidates=[]
            for s in range(low,high-7):
                if s<8:continue
                if np.max(np.diff(starts[s-8:s+8]))>4*gap:continue
                if not candidates or s>=candidates[-1]+8:candidates.append(s)
            if len(candidates)>limit:candidates=np.array(candidates)[np.linspace(0,len(candidates)-1,limit,dtype=int)].tolist()
            return candidates
        public=select(mid+8,ve,8);test=select(ve+8,nn,20);errors=select(te+8,mid,25)
        assert len(public)>=2 and len(test)>=2 and len(errors)>=2,(key,len(public),len(test),len(errors))
        dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**out)
        save(dest.with_suffix('.json'),dict(created_utc=stamp(),dataset=key,source=meta,
            original_rows=len(values),valid_windows=nn,train_windows=te,public_windows=ve-te,target_windows=nn-ve,
            starts=dict(error=errors,public=public,test=test),public_episodes=len(public),test_episodes=len(test),
            error_episodes=len(errors),target_start_timestamps=[int(starts[v]) for v in test],
            train_end_timestamp=int(tw[np.flatnonzero(good)[te-1],-1]),
            public_end_timestamp=int(tw[np.flatnonzero(good)[ve-1],-1]),
            canonical_sha=sha(dest),raw_sha=sha(src),outcome_based_selection=False,
            note='Only missingness/time eligibility affects starts. No target imputation or target-value summaries used for design. One physical target channel per dataset.'))
        print(key,'valid windows',nn,'public',len(public),'test',len(test),'error',len(errors),flush=True)

def load(key):
    z=packet(OUT/f'external/data/{key}.npz')
    for k in ['name','dataset','hash']:z[k]=str(z[k])
    for k in ['te','ve','mid']:z[k]=int(z[k])
    return z

def train_contexts(chunk=0,chunks=1):
    cfg=read(OUT/'contract.json');jobs=[(k,s) for k in cfg['datasets'] for s in cfg['predictors']['seeds']]
    import residual_prior
    for key,seed in jobs[chunk::chunks]:
        dest=OUT/f'external/models/{key}_{seed}'
        if (dest/'complete.json').exists():continue
        dd=load(key);meta=read(OUT/f'external/data/{key}.json')
        residual_prior.install_for_scene(dd['name'])
        training=dict(dd,ve=dd['mid'])
        started=time.perf_counter();net,_,_,info=dp.train(training,seed=seed,steps=cfg['predictors']['steps'])
        dest.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),dest/'model.pt')
        errs=[]
        for s in meta['starts']['error']:
            truth,mu=dp.episode(dd,net,s);errs.append(truth-mu)
        errors=np.asarray(errs);R=np.maximum(.15,np.quantile(abs(errors),.9,axis=(0,3)));pv=np.maximum(.03,np.mean(errors**2,axis=(0,3)))
        np.savez_compressed(dest/'calibration.npz',errors=errors,R=R,pvar=pv,lo=dd['lo'],hi=dd['hi'],std=dd['std'])
        for b,s in enumerate(meta['starts']['public']):
            truth,mu=dp.episode(dd,net,s)
            path=OUT/f'external/public_contexts/{key}_{seed}_{b}.npz';path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,truth=truth,mu=mu,errors=errors,R=R,pvar=pv,lo=dd['lo'],hi=dd['hi'],std=dd['std'],start=s)
        save(dest/'complete.json',dict(dataset=key,seed=seed,steps=cfg['predictors']['steps'],train_info=info,
            seconds=time.perf_counter()-started,public_contexts=len(meta['starts']['public']),
            target_contexts_created=False,training_ends_at=dd['te'],calibration_ends_at=dd['ve'],
            checkpoint_sha=sha(dest/'model.pt')))
        print('TRAINED',key,seed,round(time.perf_counter()-started,2),'seconds; no target predictions',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--phase',default='fresh');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='prepare':prepare()
    else:train_contexts(a.chunk,a.chunks)
