"""Independent replay from current local metric snapshots; no model execution."""
from pathlib import Path
import sys,csv,json
ROOT=Path(__file__).resolve().parents[3]
STAT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work/proposal/runtime'))
import numpy as np
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=read(STAT/'source_main_metrics.csv')+read(STAT/'source_additional_ue_metrics.csv')
keys={(r['scene'],int(r['block']),int(r['world']),int(r['seed']),r['method']):float(r['rmse']) for r in rows}
assert len(keys)==27000
with np.load(STAT/'resample_block_indices.npz',allow_pickle=False) as data:draws={k:data[k] for k in data.files}
results=[]
for row in read(STAT/'paired_gain_summary.csv'):
    scene=row['scene'];worlds=range(6) if row['scope']=='six_regime_summary' else [3]
    means={m:np.array([np.mean([keys[scene,b,w,z,m] for w in worlds for z in [101,211,307,401,503]]) for b in range(20)]) for m in ['our',row['fixed_comparator']]}
    a=means['our'];b=means[row['fixed_comparator']]
    point=100*(1-a.mean()/b.mean());boot=100*(1-a[draws[scene]].mean(1)/b[draws[scene]].mean(1));lo,hi=np.quantile(boot,[.025,.975])
    observed=[point,lo,hi];recorded=[float(row[k]) for k in ['relative_gain_percent','paired_ci95_low_percent','paired_ci95_high_percent']]
    assert max(abs(x-y) for x,y in zip(observed,recorded))<1e-11
    results.append({'scene':scene,'scope':row['scope'],'maximum_difference':max(abs(x-y) for x,y in zip(observed,recorded))})
(STAT/'independent_current_replay.json').write_text(json.dumps({'pass_all':True,'formal_rows':27000,'results':results},indent=2),encoding='utf-8')
print('All six current paired ranges independently replayed from updated snapshots.')
