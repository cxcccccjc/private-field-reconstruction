"""Unfitted public references to diagnose upstream forecast failure."""
from runtime import *
CACHE={}
def data(ph,key):
    if (ph,key) not in CACHE:
        CACHE[ph,key]=p.scene_data(key) if ph=='original' else packet(READERS[ph]/f'data/{key}.npz')
    return CACHE[ph,key]
def references(ph,key,start,pk,truth):
    dd=data(ph,key);last=np.asarray(dd['y'])[int(start)-1,:,-1]
    persistence=np.broadcast_to(last[:,None,None],pk['mu'].shape).copy()
    predictions={'Public persistence':bounded(persistence,pk),'Public forecast':bounded(pk['mu'],pk)}
    return {n:metrics(v,truth,pk.get('std')) for n,v in predictions.items()}
if __name__=='__main__':
    save(OUT/'public_reference_contract.json',dict(time=stamp(),method='Public persistence repeats each site\'s last public value at start-1 for the full episode. Public forecast uses the original frozen neural output. No reports or target values enter either prediction. These are diagnosis controls, never candidates or selectors.',code_sha=sha(Path(__file__)),target_count_at_registration=sum(len(list((OUT/ph/'target').glob('*.json'))) for ph in ['original','external','fresh'])))
