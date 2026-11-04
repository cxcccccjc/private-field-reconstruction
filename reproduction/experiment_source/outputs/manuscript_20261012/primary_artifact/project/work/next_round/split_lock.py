"""Select fresh test targets from metadata alone; never stratify by field values."""
from round_common import *
from data_and_prior import scene_data

def historical_starts(scene,d):
    starts=list(np.unique(np.linspace(d['ve']+10,len(d['ts'])-9,3,dtype=int)))
    for tag in ['confirmatory_v3_','confirmatory_v4_']:
        p=OLD/'results'/(tag+scene)/'split.json'
        starts.extend(json.loads(p.read_text())['starts'])
    return sorted(set(int(v) for v in starts))

def test_starts(scene,d,count=20):
    historical=historical_starts(scene,d)
    used=set(i for s in historical for i in range(s,s+8))
    cadence=max(1.,float(np.median(np.diff(d['ts']))))
    available=[s for s in range(d['ve']+8,len(d['ts'])-8)
        if not any(i in used for i in range(s,s+8))
        and np.max(np.diff(d['ts'][s-8:s+8]))<=4*cadence]
    # Greedy chronological nonoverlap followed by evenly-spaced metadata-only
    # selection. Public histories are allowed to overlap and are declared.
    packed=[]
    for s in available:
        if not packed or s>=packed[-1]+8: packed.append(s)
    chosen=np.array(packed)[np.unique(np.linspace(0,len(packed)-1,min(count,len(packed)),dtype=int))].tolist()
    return chosen,historical

def public_starts(d,count=8):
    mid=(d['te']+d['ve'])//2
    old=np.unique(np.linspace(mid+16,d['ve']-16,3,dtype=int))
    used=set(i for s in old for i in range(s,s+8))
    available=[s for s in range(mid+8,d['ve']-8) if not any(i in used for i in range(s,s+8))]
    packed=[]
    for s in available:
        if not packed or s>=packed[-1]+8:packed.append(s)
    return np.array(packed)[np.unique(np.linspace(0,len(packed)-1,min(count,len(packed)),dtype=int))].tolist()

if __name__=='__main__':
    result={}
    for scene in ['beijing','metro','occupancy']:
        d=scene_data(scene);starts,old=test_starts(scene,d)
        result[scene]={'starts':starts,'historical_excluded':old,'public_validation_starts':public_starts(d),
                       'target_timestamps':d['ts'][starts], 'dataset_sha256':d['hash'],
                       'selection':'timestamps/folds only; all new targets nonoverlapping; histories may overlap',
                       'target_count':len(starts)}
    save_json(ROOT/'test_split_lock.json',result)
    print(json.dumps({k:v['starts'] for k,v in result.items()}))
