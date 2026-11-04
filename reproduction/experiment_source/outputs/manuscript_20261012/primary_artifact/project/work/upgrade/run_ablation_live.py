"""Run the locked ablations as complete frozen packets become available.
The no-robust control preserves the selected bases/orders and joint clock
optimization, so only contamination profiling is removed.
"""
from common import *
import time
original_load=np.load

def packet_load(path,*args,**kwargs):
 p=Path(path)
 if p.name.startswith('packet_') and p.parent.name.startswith('confirmatory_v3_'):
  ready=p.with_name(p.name.replace('packet_','diagnostic_').replace('.npz','.json'))
  started=time.time()
  while not ready.exists():
   if time.time()-started>7200:raise TimeoutError(str(ready))
   time.sleep(.5)
 return original_load(path,*args,**kwargs)

np.load=packet_load
source=(B/'run_ablation.py').read_text(encoding='utf-8')
old="elif variant=='our-no-robust':pred,de=adaptive_fit(p['counts_multi'],mu,p['rad'],p['centers'],p['ng'],p['pvar'],world['eps'],[0,0,1,1],0.,steps=160,maxrank=7,seed=seed)"
new="elif variant=='our-no-robust':pred,de=change_profile(p,world['eps'],0.,base_diag,'global')"
assert old in source
source=source.replace(old,new)
namespace={'__name__':'__main__','__file__':str(B/'run_ablation.py')}
exec(compile(source,str(B/'run_ablation.py'),'exec'),namespace)
