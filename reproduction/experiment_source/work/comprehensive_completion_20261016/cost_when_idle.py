"""Wait on this experiment's receipts, then time in this same process."""
from completion_env import *
import cost_complete as cc
cc.register();beg=time.time()
while True:
    ready=all((OUT/f'{n}_execution.json').exists() and read(OUT/f'{n}_execution.json').get('complete') for n in ['replay','components','stress','channels','adaptive'])
    if ready and not cc.ee['other_python_pids']():break
    time.sleep(15)
print('ALL EXPERIMENT LANES IDLE; COST START',round(time.time()-beg),flush=True)
cc.run()
