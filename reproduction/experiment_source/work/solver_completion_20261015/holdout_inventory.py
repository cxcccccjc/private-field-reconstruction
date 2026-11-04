"""Select possible unused temporal episodes using timestamps/index metadata only."""
from runtime import *
result=[]
for ph,path in READERS.items():
    keys=read(path/'execution_contract.json')['auxiliary_library']
    for key in keys:
        meta=read(path/f'data/{key}.json')
        with np.load(path/f'data/{key}.npz',allow_pickle=False) as z:
            starts=z['ts'];ve=int(z['ve'])
        gap=max(1.,float(np.median(np.diff(starts))));old=meta['starts']['test']
        exposed=set()
        for start in old:exposed.update(range(start-8,start+8))
        eligible=[]
        for start in range(ve+8,len(starts)-7):
            if any(j in exposed for j in range(start-8,start+8)):continue
            if np.max(np.diff(starts[start-8:start+8]))>4*gap:continue
            if eligible and start<eligible[-1]+16:continue
            eligible.append(start)
        result.append(dict(phase=ph,dataset=key,old_target_episodes=len(old),valid_windows=len(starts),
            strictly_disjoint_context_and_target_starts=eligible,
            target_only_no_overlap_starts=[start for start in range(ve+8,len(starts)-7,8) if not any(j in set(k for x in old for k in range(x,x+8)) for j in range(start,start+8))],
            limitation='Same physical source and already loaded canonical series. This checks registered episode overlap, not proof of universal non-exposure or an independent source. No target values read by this script.'))
save(OUT/'validation/holdout_inventory.json',result)
for z in result:print(z['phase'],z['dataset'],'strict unused',len(z['strictly_disjoint_context_and_target_starts']),z['strictly_disjoint_context_and_target_starts'])
