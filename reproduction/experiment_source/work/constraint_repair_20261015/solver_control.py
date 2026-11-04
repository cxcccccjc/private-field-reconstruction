"""Same new numerical solver, without either statistical constraint change."""
from core import *
from regression import weight,public_inputs,jobs,policy_for,scene_for
import argparse

def public(phase,chunk,chunks):
    if phase=='fresh':cases=read(OUT/'fresh/external/execution_contract.json')['public_cases']
    else:cases=jobs(phase)
    for case in cases[chunk::chunks]:
        dst=OUT/f'{phase}/solver_control/public/{r.label(case)}.json'
        if dst.exists():continue
        if phase=='fresh':
            root=OUT/'fresh/external';inp=packet(root/f'public_packets/{r.label(case)}.npz');v=packet(root/f'public_results/{r.label(case)}.npz')
            base=v['Base'];truth=v['truth'];sc=read(OUT/'fresh/contract.json')['datasets'][case[0]]['source_scene']
            pol=read(root/'policies.json')['policies'][case[0]][str(case[-1])]['our']
        else:inp,base,truth=public_inputs(phase,case);sc=scene_for(phase,case[0]);pol=policy_for(phase,case)
        pred,diag=fit(inp,sc,case[-1],pol,strength=0.,hard=False)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),Base=base,truth=truth,aux=pred)
        save(dst,dict(case=case,diagnostics=diag))
    print('NUMERICS PUBLIC',phase,chunk,flush=True)

def select(phase):
    dst=OUT/f'{phase}/solver_control/policy.json'
    if dst.exists():return
    assert not list((OUT/f'{phase}/solver_control/target').glob('*'))
    cases=[read(v)['case'] for v in (OUT/f'{phase}/solver_control/public').glob('*.json')]
    expected={'external':176,'original':96,'fresh':160}[phase];assert len(cases)==expected
    policies={}
    for key in dict.fromkeys(c[0] for c in cases):
        policies[key]={}
        for ep in [1.,4.]:
            vals=[packet(OUT/f'{phase}/solver_control/public/{r.label(c)}.npz') for c in cases if c[0]==key and c[-1]==ep]
            policies[key][str(ep)]=weight([v['Base'] for v in vals],[v['aux'] for v in vals],[v['truth'] for v in vals])
    save(dst,dict(frozen_utc=stamp(),policies=policies,rule='Same numerical solver as full correction, strength=0, hard=False, no Base guard; public-only recalibrated weight.'))

def target(phase,chunk,chunks):
    weights=read(OUT/f'{phase}/solver_control/policy.json')['policies']
    if phase=='fresh':root=OUT/'fresh/external';cases=read(root/'execution_contract.json')['target_cases']
    elif phase=='external':root=OLD/'external';cases=read(root/'execution_contract.json')['target_cases']
    else:cases=r.cases();ct=read(r.OUT/'contract.json')
    for case in cases[chunk::chunks]:
        dst=OUT/f'{phase}/solver_control/target/{r.label(case)}.json'
        if dst.exists():continue
        if phase=='original':
            tag=r.label(case);inp=r.infer_inputs(case[0],packet(ROOT/ct['assets'][tag]['packet']));old=packet(r.OUT/f'results/{tag}.npz')
            base=old['our'];truth=old['truth'];ep=float(ct['worlds'][case[-1]]['eps']);sc=case[0];std=r.bounds(sc)['std'];pol=ct['policies'][sc][str(ep)]
        else:
            pth=root/f'target_results/{r.label(case)}.json'
            while not pth.exists():time.sleep(5)
            inp=packet(root/f'target_packets/{r.label(case)}.npz');old=packet(pth.with_suffix('.npz'));base=old['Base'];truth=old['truth'];ep=case[-1]
            cfg=read(OUT/'fresh/contract.json') if phase=='fresh' else read(OLD/'contract.json')
            sc=cfg['datasets'][case[0]]['source_scene'];std=inp['std'];pol=read(root/'policies.json')['policies'][case[0]][str(ep)]['our']
        aux,diag=fit(inp,sc,ep,pol,strength=0.,hard=False);pred=base+weights[case[0]][str(ep)]*(aux-base)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),prediction=pred)
        save(dst,dict(case=case,eps=ep,metrics=metrics(pred,truth,std),diagnostics=diag))
    print('NUMERICS TARGET',phase,chunk,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--phase',default='external');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='public':public(a.phase,a.chunk,a.chunks)
    elif a.mode=='select':select(a.phase)
    else:target(a.phase,a.chunk,a.chunks)
