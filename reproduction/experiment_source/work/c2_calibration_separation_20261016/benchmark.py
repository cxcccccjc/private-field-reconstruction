"""Public-input timing only; no policy selection or target evaluation."""
from pathlib import Path
import sys, time, json
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'work/solver_completion_20261015'))
import runtime as rt
import solver

rows=[]
for sc in ['metro', 'beijing', 'occupancy']:
    ca=[sc,211,0,4.]
    pk,base,y=rt.get_public('original',ca)
    bank=rt.bank('original',sc,4.)
    for name in ['previous_GLS','candidate_NLL']:
        start=time.perf_counter()
        pred,diag=solver.fit(sc,pk,4.,name,bank[name])
        row=dict(scene=sc,name=name,seconds=time.perf_counter()-start,shape=list(pred.shape))
        rows.append(row);print(json.dumps(row),flush=True)
print('TOTAL',sum(r['seconds'] for r in rows),flush=True)
