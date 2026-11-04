from supplement_runtime import *
import argparse
HOUR=ROOT/'outputs/confirmation_hour1_20261015'
STRONG=ROOT/'outputs/fusion_followup_20261015/strong_fresh'

def register():
    dest=OUT/'old_gls/contract.json'
    if dest.exists():return read(dest)
    fc=read(HOUR/'contract.json');controls=read(STRONG/'contract.json')
    cases=[x for x in fc['cases'] if x[1] in [101,211] and x[3]<20 and x[4] in [0,3]]
    assert len(cases)==480
    cfg=dict(created_utc=stamp(),cases=cases,policies=controls['policies'],worlds=fc['worlds'],
        fixed_solver=read(OUT/'contract.json')['solver'],sources={str(v.relative_to(ROOT)):sha(v) for v in r.dependencies()},
        inherited_results='Frozen confirmation and strong_fresh predictions; reproduced old GLS must match before strict results are accepted.',
        code_sha={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    save(dest,cfg);return cfg

def run(chunk,chunks,pilot=False):
    cfg=register();jobs=cfg['cases']
    if pilot:jobs=[[sc,101,0,0,wi] for sc in r.SCENES for wi in [0,3]]
    for j,case in enumerate(jobs[chunk::chunks]):
        key='_'.join(map(str,case));dest=OUT/'old_gls/results'/f'{key}.json'
        if dest.exists():continue
        sc,prior,rep,b,wi=case;eps=cfg['worlds'][wi]['eps']
        pk=packet(HOUR/f'packets/{key}.npz');old=packet(STRONG/f'results/{key}.npz')
        assert np.array_equal(pk['truth'],old['truth'])
        a,z,diag=gls_refined(sc,pk,eps,cfg['policies'][sc][str(float(eps))]['GLS'])
        err=float(np.max(abs(a-old['GLS'])));assert err<1e-9,(key,err)
        assert diag['refined_objective']<=diag['original_objective']+1e-10
        preds={'our':old['our'],'Base':old['original'],'GLS160':a,'GLS-refined':z,
               'Scalar-D10':old['Scalar-D10'],'Scalar-D6':old['Scalar-D6']}
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest.with_suffix('.npz'),truth=pk['truth'],**preds)
        save(dest,dict(case=case,eps=eps,metrics={k:metrics(v,pk['truth']) for k,v in preds.items()},
            diagnostic=diag,original_replay_max_difference=err,source_packet=str((HOUR/f'packets/{key}.npz').relative_to(ROOT))))
        if j%5==0:print('GLS',chunk,j,key,'seconds',round(diag['old_seconds']+diag['refinement_seconds'],2),flush=True)
    save(OUT/f'old_gls/worker_{"pilot" if pilot else chunk}.json',dict(complete=True,cases=len(jobs[chunk::chunks])))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    run(a.chunk,a.chunks,a.pilot)
