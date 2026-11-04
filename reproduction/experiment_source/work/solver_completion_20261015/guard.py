"""Local second repair: public upper-limit forecast trips suppress Base contamination.

Developed on exposed regression only; never selects using target error.
"""
from runtime import *
import argparse
sp=importlib.util.spec_from_file_location('public_refs_guard',Path(__file__).with_name('simple_references.py'))
simple=importlib.util.module_from_spec(sp);sp.loader.exec_module(simple)
def mask(pk):
    hi=np.asarray(pk['hi'])[:,None,None]
    tol=64*np.finfo(float).eps*np.maximum(1.,abs(hi))
    return np.any(pk['mu']>=hi-tol,axis=(1,2))[:,None,None]

def register():
    dst=OUT/'guard/contract.json'
    if dst.exists():return
    save(dst,dict(time=stamp(),code_sha=sha(Path(__file__)),reason='Completed GLS fixes inherited branch, but the known SML regression case retains 571.6 ppm through a small mixture contribution from Base=9918.7 ppm. Its public autoregressive forecast reaches the original 10000 ppm physical upper bound.',
        rule='At a site whose public full-episode forecast reaches the pre-existing physical upper bound, output the primary publicly selected auxiliary for the entire episode. Else use one public-fitted weight. No new numerical physical threshold and no interval around the bad forecast.',
        calibration='Refit the original 0.05 ridge weight on preceding public coordinates of nontripped sites. The candidate/configuration remains the completed primary. If no such coordinate exists, weight=0 and guard still overrides at tripped sites.',
        control='Guard-to-persistence: on exactly the same tripped sites replace completed output by last public value; elsewhere keep completed output. No target use.',
        scope='Positive upper-clipping instability only; lower boundary can be a legitimate zero traffic count. Not a universal anomaly detector or global accuracy guarantee.',
        privacy='Same D10 histograms; gate uses public context only. Conditional/context-varying mixture, not the old unconditional constant-weight risk identity.',
        development='Designed after the complete 2744-case exposed regression. Initial disjoint-time jobs were already executing, but their aggregate or individual outcome values had not been inspected for this design. Treat the additional evaluation as a disclosed follow-up replication, not the original two-variant preregistration.',
        preserve_screen=read(OUT/'contract.json')['thresholds'],manuscript_unchanged=True))

def calibrate():
    dst=OUT/'guard/policies.json'
    if dst.exists():return
    assert read(OUT/'guard/contract.json')['code_sha']==sha(Path(__file__))
    original=read(OUT/'policies.json')['policies'];pol={}
    for ph in ['original','external','fresh']:
        pol[ph]={}
        for key,epss in original[ph].items():
            pol[ph][key]={}
            for ep,rule in epss.items():
                cs=[ca for ca in public_cases(ph) if ca[0]==key and ca[-1]==float(ep)];bs=[];aa=[];ys=[];trips=0;sites=0
                name=rule['primary']['partner'];cf=rule['primary']['config'];pn='GLS:'+cf['id'] if name=='GLS' else name
                for ca in cs:
                    pk,base,y=get_public(ph,ca);v=packet(OUT/f'{ph}/public/{r.label(ca)}.npz');flag=mask(pk)[:,0,0];trips+=int(flag.sum());sites+=len(flag)
                    if (~flag).any():bs.append(base[~flag]);aa.append(v[pn][~flag]);ys.append(y[~flag])
                w=choose_weight(bs,aa,ys) if bs else dict(weight=0.,public_objective=None)
                pol[ph][key][ep]=dict(rule['primary'],**w,public_tripped_sites=trips,public_site_episodes=sites)
    save(dst,dict(frozen_utc=stamp(),policies=pol,main_policy_sha=sha(OUT/'policies.json'),code_sha=sha(Path(__file__))))

def run(holdout=False):
    policies=read(OUT/'guard/policies.json');assert policies['code_sha']==sha(Path(__file__))
    jobs=read(OUT/'holdout/contract.json')['jobs'] if holdout else [(ph,)+tuple(ca) for ph in ['original','external','fresh'] for ca in target_cases(ph)]
    for i,job in enumerate(jobs):
        ph=job[0];ca=job[1:];key=ca[0];label=r.label(job if holdout else ca)
        folder='holdout' if holdout else ph;dst=OUT/f'guard/{folder}/{label}.json'
        if dst.exists():continue
        if holdout:
            pk=packet(OUT/f'holdout/packets/{label}.npz');v=packet(OUT/f'holdout/target/{label}.npz');ep=float(ca[-1]);start=int(pk['start'])
        else:
            pk,_,_,_,ep=get_target(ph,ca);v=packet(OUT/f'{ph}/target/{label}.npz');start=int(pk['start'])
        rule=policies['policies'][ph][key][str(ep)];flag=mask(pk);base=v['Base'];aux=v['our-completed-auxiliary'];truth=v['truth']
        ordinary=mix(base,aux,rule['weight'],pk);pred=np.where(flag,aux,ordinary)
        dd=simple.data(ph,key);last=dd['y'][start-1,:,-1][:,None,None];pers=np.broadcast_to(last,base.shape)
        control=bounded(np.where(flag,pers,v['our-completed']),pk);pred=bounded(pred,pk)
        assert np.isfinite(pred).all()
        meta=dict(phase=ph,dataset=key,predictor=ca[1],repeat=0 if ph=='original' else ca[2],block=ca[2] if ph=='original' else ca[3],eps=ep,condition=r.WORLD_NAMES[ca[-1]] if ph=='original' else 'eps'+str(int(ep)))
        arrays(dst.with_suffix('.npz'),truth=truth,**{'our-guarded':pred,'Guard-to-persistence':control})
        save(dst,dict(case=list(job),meta=meta,tripped_sites=int(flag.sum()),site_episodes=len(flag),weight=rule['weight'],metrics={n:metrics(x,truth,pk.get('std')) for n,x in [('our-guarded',pred),('Guard-to-persistence',control)]},maximum_output=float(pred.max()),maximum_case_error=float(abs(pred-truth).max()),policy_sha=sha(OUT/'guard/policies.json')))
        if i%250==0:print('GUARD',folder,i,flush=True)
    save(OUT/f'guard/{"holdout" if holdout else "regression"}_complete.json',dict(cases=len(jobs),time=stamp()))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');a=ap.parse_args()
    if a.mode=='register':register();calibrate()
    else:run(a.mode=='holdout')
