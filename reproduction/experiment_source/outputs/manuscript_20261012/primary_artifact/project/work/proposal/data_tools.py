"""Leakage-conscious loaders for real fixed-sensor data used as MCS proxies.

Unscaled values retain NaNs and timestamps. No interpolation is performed.
Privacy workers, participation, trajectories, and attacks are NOT in these datasets.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'

def calendar(index):
    hour=index.hour+index.minute/60.0
    day=index.dayofweek
    return np.stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),np.sin(2*np.pi*day/7),np.cos(2*np.pi*day/7)],axis=1).astype('float32')

def package(name,values,index,channels,task_notes,extra=None):
    return {'scene':name,'values':np.asarray(values,dtype='float32'),
            'valid':np.isfinite(values),'time_unix_s':np.asarray(index.astype('datetime64[s]').astype('int64')),
            'calendar':calendar(index),'channels':np.asarray(channels,dtype='U'),
            'task_notes':np.asarray(task_notes,dtype='U'),**(extra or {})}

def load_beijing(pollutant='PM2.5'):
    frames=[]
    for p in sorted((DATA/'beijing').rglob('PRSA_Data_*.csv')):
        f=pd.read_csv(p)
        f['timestamp']=pd.to_datetime(f[['year','month','day','hour']])
        frames.append(f[['timestamp','station',pollutant]])
    df=pd.concat(frames,ignore_index=True)
    wide=df.pivot(index='timestamp',columns='station',values=pollutant).sort_index()
    ix=pd.date_range(wide.index.min(),wide.index.max(),freq='h')
    wide=wide.reindex(ix)
    return package('beijing',wide.to_numpy(),ix,list(wide.columns),
        'Real PM2.5 observations at 12 fixed stations. Spatial field proxy; all MCS worker participation is simulated.')

def load_metro():
    p=next((DATA/'metro').glob('*.csv.gz'))
    df=pd.read_csv(p,parse_dates=['date_time'])
    # Duplicate weather-condition records may share a time. Mean dedup occurs before time split.
    series=df.groupby('date_time')['traffic_volume'].mean().sort_index()
    ix=pd.date_range(series.index.min(),series.index.max(),freq='h')
    series=series.reindex(ix)
    return package('metro',series.to_numpy()[:,None],ix,['traffic_volume'],
        'One real traffic station. Temporal-completion proxy only; do not claim spatial traffic coverage or native mobile workers.')

def load_occupancy(target='CO2'):
    frames=[]
    for p in sorted((DATA/'occupancy').glob('*.txt')):
        df=pd.read_csv(p,index_col=0,parse_dates=['date'])
        # Sensor logger timestamps alternate exact minutes and one second short. Round to nearest minute.
        df['date']=df['date'].dt.round('min')
        frames.append(df)
    data=pd.concat(frames,ignore_index=True).groupby('date').mean(numeric_only=True).sort_index()
    ix=pd.date_range(data.index.min(),data.index.max(),freq='min')
    data=data.reindex(ix)
    return package('occupancy',data[target].to_numpy()[:,None],ix,[target],
        'One real office room. Indoor environmental sensing proxy. All participant membership and reports are simulated.',
        extra={'occupancy_label':data['Occupancy'].to_numpy(dtype='float32'),
               'aux_environment':data[['Temperature','Humidity','Light','CO2','HumidityRatio']].to_numpy(dtype='float32'),
               'aux_channels':np.asarray(['Temperature','Humidity','Light','CO2','HumidityRatio'],dtype='U')})

def time_split(length, train_fraction=.6, val_fraction=.2, window=0):
    """Ranges are chronological. window is an optional purged region before next split."""
    a=int(length*train_fraction); b=int(length*(train_fraction+val_fraction))
    return {'train':(0,max(0,a-window)),'val':(a,max(a,b-window)),'test':(b,length)}

def load_uji():
    """Record-wise Wi-Fi captures; not a regular spatiotemporal grid.

    Missing AP detection is NOT worker nonparticipation. Official test user 0
    pools validation contributors, so do not evaluate identity attacks there.
    """
    frames=[]
    for name,is_train in [('trainingData.csv',True),('validationData.csv',False)]:
        p=next((DATA/'ujiindoorloc').rglob(name))
        f=pd.read_csv(p).copy(); f['official_train']=is_train
        frames.append(f)
    f=pd.concat(frames,ignore_index=True).sort_values('TIMESTAMP',kind='stable')
    wap=[c for c in f.columns if c.startswith('WAP')]
    rss=f[wap].to_numpy(dtype='float32'); detected=(rss!=100)
    rss=np.where(detected,rss,np.nan)
    ix=pd.DatetimeIndex(pd.to_datetime(f['TIMESTAMP'],unit='s'))
    return package('ujiindoorloc',rss,ix,wap,
        'Real smartphone-contributed Wi-Fi captures. Record-wise irregular data; AP nondetection mask differs from worker participation. Official test USERID 0 pools contributors.',
        extra={'ap_detected':detected,'coordinates':f[['LONGITUDE','LATITUDE']].to_numpy(dtype='float32'),
               'floor':f['FLOOR'].to_numpy(),'building':f['BUILDINGID'].to_numpy(),
               'space':f['SPACEID'].to_numpy(),'user_id':f['USERID'].to_numpy(),
               'phone_id':f['PHONEID'].to_numpy(),'official_train':f['official_train'].to_numpy()})

def normalize_train(values,train_stop):
    """Training-only column normalization. Leaves missing entries as NaN."""
    m=np.nanmean(values[:train_stop],axis=0)
    s=np.nanstd(values[:train_stop],axis=0)
    s=np.where(s<1e-6,1,s)
    return (values-m)/s,m,s

def export():
    summaries=[]
    for fn in [load_beijing,load_metro,load_occupancy,load_uji]:
        d=fn(); filename=DATA/(d['scene']+'_canonical.npz')
        np.savez_compressed(filename,**d)
        v=d['values']; ts=d['time_unix_s']
        summary={'scene':d['scene'],'path':str(filename),'shape':list(v.shape),
                 'date_start':str(pd.Timestamp(int(ts[0]),unit='s')),
                 'date_end':str(pd.Timestamp(int(ts[-1]),unit='s')),
                 'valid_fraction':float(np.isfinite(v).mean()),
                 'channels':d['channels'].tolist(),'task_notes':str(d['task_notes']),
                 'chronological_default_split':time_split(len(v),window=48)}
        if d['scene']=='ujiindoorloc':
            summary.pop('chronological_default_split')
            mask=d['official_train']
            summary.update(official_train_records=int(mask.sum()),official_test_records=int((~mask).sum()),
                train_user_ids=np.unique(d['user_id'][mask]).tolist(),test_user_ids=np.unique(d['user_id'][~mask]).tolist(),
                split_instruction='Use official_train flag; within training create user/session-group validation, keep official test untouched.',
                mask_caution='valid marks AP detection, NOT participant contribution mask')
        summaries.append(summary)
        compact=dict(summary); compact['channels_count']=len(compact.pop('channels'))
        print(json.dumps(compact,ensure_ascii=False),flush=True)
    (DATA/'canonical_summary.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': export()
