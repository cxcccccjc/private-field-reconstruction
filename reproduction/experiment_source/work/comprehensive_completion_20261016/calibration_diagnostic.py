"""Frozen-family weight sensitivity using preceding public predictions only."""
from completion_env import *
rows=[];base=rules()
for sc in r.SCENES:
 for ep in [1.,4.]:
  pp=base[sc][str(ep)]['primary'];name=pp['partner']
  key='GLS:'+pp['config']['id'] if name=='GLS' else name
  cases=[ca for ca in rt.public_cases('original') if ca[0]==sc and ca[-1]==ep]
  vals={tuple(ca):packet(PREV/f'original/public/{r.label(ca)}.npz') for ca in cases}
  blocks=sorted(set(ca[2] for ca in cases))
  for n in [2,4,6,8]:
   for side in ['first','last']:
    bs=blocks[:n] if side=='first' else blocks[-n:]
    v=[vals[tuple(ca)] for ca in cases if ca[2] in bs]
    fit=rt.choose_weight([z['Base'] for z in v],[z[key] for z in v],[z['truth'] for z in v])
    row=dict(scene=sc,eps=ep,blocks=n,side=side,partner=name,weight=fit['weight'],frozen_weight=pp['weight'],scope='Weight stability conditional on the already selected family; no target data, not an independent selection test.')
    rest=[vals[tuple(ca)] for ca in cases if ca[2] not in bs]
    if rest:
     row['other_public_rmse']=float(np.mean([metrics(z['Base']+fit['weight']*(z[key]-z['Base']),z['truth'])['rmse'] for z in rest]))
     row['other_public_base_rmse']=float(np.mean([metrics(z['Base'],z['truth'])['rmse'] for z in rest]))
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT/'analysis/public_weight_stability.csv',index=False)
print(pd.DataFrame(rows).groupby(['scene','eps']).weight.agg(['min','max']).to_string())
