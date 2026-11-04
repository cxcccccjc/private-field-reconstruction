"""Explicit timing wrapper; predictions and acquisition match run_main.py.

PCKV's simulation encoders run before the timer. Recompute each authors'
aggregation from its cached private counts inside the measured estimator stage.
All fit clocks use perf_counter. Report selection is unchanged.
"""
from round_common import *

def cached_pckv_prediction(method,mu,d,world,diag,gamma):
    from baseline_validation import decode_pckv_author
    C,T,Q=mu.shape;pack=diag['packets']
    if method=='PCKV-GRR (7 cells)':
        center=np.broadcast_to(((d['lo']+d['hi'])/2)[:,None,None],mu.shape)
        radius=np.broadcast_to(((d['hi']-d['lo'])/2)[:,None],(C,T))
        pred=decode_pckv_author(pack['raw'],center,radius,world['eps'])
    elif method=='PCKV-GRR+public-prior (7 cells)':
        pred=decode_pckv_author(pack['old_center'],mu,np.asarray(diag['old_radius']),world['eps'])
    else:
        center=np.asarray(diag['calibrated_center']);radius=np.asarray(diag['calibrated_radius'])
        pred=decode_pckv_author(pack['calibrated_center'],center,radius,world['eps'])
        if method=='PCKV-GRR+calibrated-context (7 cells)':
            pred=gamma*np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None])+(1-gamma)*center
    return np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None])

source=(ROOT/'run_main.py').read_text(encoding='utf-8')
needle="else:pred=pckv_fields[method];diag=pckv_diag"
assert source.count(needle)==1
source=source.replace(needle,"else:\n                pred=cached_pckv_prediction(method,mu,d,world,pckv_diag,gamma);diag=pckv_diag\n                assert np.max(abs(pred-pckv_fields[method]))<1e-12,'Cached aggregation differs from public validation'")
source=source.replace("if method.startswith('PCKV'):seconds=pckv_seconds", "# PCKV clock now measures cached aggregation only.")
source=source.replace("st=time.time()", "st=time.perf_counter()").replace("seconds=time.time()-st", "seconds=time.perf_counter()-st")
source=source.replace("previous_seconds=time.time()-st", "previous_seconds=time.perf_counter()-st")
source=source.replace("jobs=jobs[args.chunk::args.chunks];assets={};stopped=False", "np.random.default_rng(91217).shuffle(jobs)\n    jobs=jobs[args.chunk::args.chunks];assets={};stopped=False")
source=source.replace("out,hashes=begin_run(f'main_{scene}_{args.chunk}',config);", "config['execution_wrapper']='run_main_exact.py';config['pckv_clock']='cached private aggregation, excludes all local encoding';\n    out,hashes=begin_run(f'main_{scene}_{args.chunk}',config);")
exec(compile(source,str(ROOT/'run_main_exact.py'),'exec'),{'__name__':'__main__','__file__':str(ROOT/'run_main_exact.py'),'cached_pckv_prediction':cached_pckv_prediction})
