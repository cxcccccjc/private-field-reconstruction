from common import *
import time
original_load=np.load
def safe_load(path,*args,**kwargs):
 p=Path(path)
 if p.name.startswith('packet_') and p.parent.name.startswith('confirmatory_v4_'):
  ready=p.with_name(p.name.replace('packet_','diagnostic_').replace('.npz','.json'));start=time.time()
  while not ready.exists():
   if time.time()-start>7200:raise TimeoutError(str(ready))
   time.sleep(.5)
 return original_load(path,*args,**kwargs)
np.load=safe_load
source=(B/'run_ablation.py').read_text(encoding='utf-8')
source=source.replace("begin_run('ablation_'+scene", "begin_run('ablation_v4_'+scene")
old="elif variant=='our-no-robust':pred,de=adaptive_fit(p['counts_multi'],mu,p['rad'],p['centers'],p['ng'],p['pvar'],world['eps'],[0,0,1,1],0.,steps=160,maxrank=7,seed=seed)"
source=source.replace(old,"elif variant=='our-no-robust':pred,de=change_profile(p,world['eps'],0.,base_diag,'global')")
exec(compile(source,str(B/'run_ablation_v4.py'),'exec'),{'__name__':'__main__','__file__':str(B/'run_ablation_v4.py')})
