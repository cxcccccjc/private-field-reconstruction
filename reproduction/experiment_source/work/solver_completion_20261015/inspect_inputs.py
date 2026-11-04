from pathlib import Path
import sys, json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work/constraint_repair_20261015'))
import core
s=core.s
from regression import jobs,public_inputs
print('modules', {k:str(getattr(s,k).__file__) for k in ['c','d','m','o','dp']})
print('allowlist',core.u.ALLOWLIST)
for scene in core.r.SCENES:
    print('grid',scene,len(s.c.candidates(scene,'GLS')),s.c.candidates(scene,'GLS'))
print('original public cases',len(jobs('original')),jobs('original')[:3])
case=jobs('original')[0];inp,base,y=public_inputs('original',case)
print('public keys',list(inp), 'shapes',{k:getattr(v,'shape',None) for k,v in inp.items()})
print('original choices',s.c.OUT,core.q.OUT,core.r.x.OUT)
for group,path in [('external',core.OLD/'external'),('fresh',core.OUT/'fresh/external')]:
    cfg=s.read(path/'execution_contract.json')
    print(group,'counts',len(cfg['public_cases']),len(cfg['target_cases']))
    for key in cfg['auxiliary_library']:
        print(group,key,'lib',cfg['auxiliary_library'][key])
        d=s.read(path/f'data/{key}.json')
        print('data metadata',key,{k:v for k,v in d.items() if k in ['valid_windows','train_windows','public_windows','target_windows','starts','source']})
