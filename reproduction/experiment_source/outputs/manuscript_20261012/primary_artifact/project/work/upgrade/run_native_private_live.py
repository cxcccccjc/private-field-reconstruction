from common import *
import time
original_load=np.load
def safe_load(path,*args,**kwargs):
 p=Path(path)
 if p.name.startswith('packet_') and p.parent.name.startswith('confirmatory_v3_'):
  ready=p.with_name(p.name.replace('packet_','diagnostic_').replace('.npz','.json'));start=time.time()
  while not ready.exists():
   if time.time()-start>7200:raise TimeoutError(str(ready))
   time.sleep(.5)
 return original_load(path,*args,**kwargs)
np.load=safe_load
from native_private_comparisons import main
main()
