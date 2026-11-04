from core import *
import argparse

VARIANTS={'our':(.25,4.,True),'Anchor-only':(.25,4.,False),'Envelope-only':(0.,4.,True),
          'k2':(.25,2.,True),'k8':(.25,8.,True)}

def weight(base,aux,truth):
    error=np.concatenate([(b-y).ravel() for b,y in zip(base,truth)])
    delta=np.concatenate([(a-b).ravel() for a,b in zip(aux,base)])
    den=float(np.mean(delta**2)+.05*np.mean(error**2))
    return float(np.clip(-np.mean(error*delta)/den,0,1)) if den else 0.

def make_aux(inp,sc,eps,policy,variants):
    preds={};diags={}
    for name in variants:
        a,k,h=VARIANTS[name];preds[name],diags[name]=fit(inp,sc,eps,policy,a,k,h)
    return preds,diags

def jobs(phase):
    if phase=='external':return read(OLD/'external/execution_contract.json')['public_cases']
    return r.x.cases('public')

def policy_for(phase,case):
    if phase=='external':return read(OLD/'external/policies.json')['policies'][case[0]][str(case[-1])]['our']
    return r.selected_policies()[case[0]][str(case[-1])]

def scene_for(phase,key):
    return read(OLD/'contract.json')['datasets'][key]['source_scene'] if phase=='external' else key

def public_inputs(phase,case):
    tag=r.label(case)
    if phase=='external':
        inp=packet(OLD/f'external/public_packets/{tag}.npz');orig=packet(OLD/f'external/public_results/{tag}.npz')
        return inp,orig['Base'],orig['truth']
    inp=packet(r.x.src('public',case));orig=packet(r.x.OUT/'public_predictions'/f'{q.label(case)}.npz')
    return inp,orig['our'],inp['truth']

def public(phase,chunk,chunks):
    variants=list(VARIANTS) if phase=='external' else ['our']
    for i,case in enumerate(jobs(phase)[chunk::chunks]):
        dst=OUT/f'{phase}/public/{r.label(case)}.json'
        if dst.exists():continue
        inp,base,truth=public_inputs(phase,case);sc=scene_for(phase,case[0]);pol=policy_for(phase,case)
        preds,diags=make_aux(inp,sc,case[-1],pol,variants)
        dst.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dst.with_suffix('.npz'),truth=truth,Base=base,**preds)
        save(dst,dict(case=case,diagnostics=diags));print('PUBLIC',phase,i,r.label(case),flush=True)

def select(phase):
    dst=OUT/f'{phase}/policies.json'
    if dst.exists():return
    assert not list((OUT/f'{phase}/target').glob('*.json'))
    policies={};variants=list(VARIANTS) if phase=='external' else ['our']
    for key in dict.fromkeys(ca[0] for ca in jobs(phase)):
        policies[key]={}
        for ep in [1.,4.]:
            cases=[ca for ca in jobs(phase) if ca[0]==key and ca[-1]==ep]
            vals=[packet(OUT/f'{phase}/public/{r.label(ca)}.npz') for ca in cases]
            inputs=[public_inputs(phase,ca)[0] for ca in cases]
            pol=dict(inherited=policy_for(phase,cases[0]),weights={})
            for name in variants:
                strength,k,hard=VARIANTS[name]
                bases=[guarded_base(v['Base'],inp,k) if hard else v['Base'] for v,inp in zip(vals,inputs)]
                pol['weights'][name]=weight(bases,[v[name] for v in vals],[v['truth'] for v in vals])
            policies[key][str(ep)]=pol
    save(dst,dict(frozen_utc=stamp(),policies=policies,code_sha=sha(Path(__file__).with_name('core.py')),
        public_inputs=len(jobs(phase)),role='exposed regression; constants fixed before new-source targets'))
    print('FROZEN',phase,flush=True)

def assemble(base,aux,old,inp,pol):
    out={'Base':base,'our-002':old,'Base+envelope':guarded_base(base,inp),'Postclip-only':guarded_base(old,inp)}
    for name,a in aux.items():
        strength,k,hard=VARIANTS[name];w=pol['weights'][name]
        out[name]=mix(base,a,w,inp,k) if hard else base+w*(a-base)
    out['repaired auxiliary']=aux['our'];out['Frozen-weight']=mix(base,aux['our'],pol['inherited']['weight'],inp)
    return out

def target(phase,chunk,chunks):
    policy=read(OUT/f'{phase}/policies.json');assert policy['code_sha']==sha(Path(__file__).with_name('core.py'))
    policies=policy['policies'];variants=list(VARIANTS) if phase=='external' else ['our']
    if phase=='external':cases=read(OLD/'external/execution_contract.json')['target_cases']
    else:cases=r.cases();contract=read(r.OUT/'contract.json')
    for j,case in enumerate(cases[chunk::chunks]):
        tag=r.label(case);dst=OUT/f'{phase}/target/{tag}.json'
        if dst.exists():continue
        if phase=='external':
            inp_path=OLD/f'external/target_packets/{tag}.npz';old_path=OLD/f'external/target_results/{tag}.npz'
            inp=packet(inp_path);original=packet(old_path);base=original['Base'];old=original['our'];ep=case[-1];std=inp['std']
        else:
            asset=contract['assets'][tag];inp_path=ROOT/asset['packet'];old_path=r.OUT/f'results/{tag}.npz'
            assert sha(inp_path)==asset['packet_hash']
            raw=packet(inp_path);inp=r.infer_inputs(case[0],raw);original=packet(old_path)
            base=original['our'];old=original['public_pair'];ep=contract['worlds'][case[-1]]['eps'];std=r.bounds(case[0])['std']
        truth=original['truth'];sc=scene_for(phase,case[0]);pol=policies[case[0]][str(float(ep))]
        start=time.perf_counter();aux,diags=make_aux(inp,sc,ep,pol['inherited'],variants)
        pred=assemble(base,aux,old,inp,pol)
        if phase=='external':pred.update({k:v for k,v in original.items() if k not in ['truth','our','auxiliary','Base']})
        lo,hi,_,_=envelope(inp);inside=(truth>=lo)&(truth<=hi);err=pred['our']-truth
        assert np.isfinite(pred['our']).all() and np.all(pred['our']>=lo) and np.all(pred['our']<=hi)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=truth,**pred)
        save(dst,dict(case=case,eps=ep,metrics={n:metrics(v,truth,std) for n,v in pred.items()},diagnostics=diags,
            seconds=time.perf_counter()-start,packet_sha=sha(inp_path),old_predictions_sha=sha(old_path),
            envelope=dict(nodes=int(truth.size),covered=int(inside.sum()),base_outside=int(((base<lo)|(base>hi)).sum()),
                old_outside=int(((old<lo)|(old>hi)).sum()),new_outside=0,
                mse_inside=float(np.mean(err[inside]**2)) if inside.any() else None,
                mse_outside=float(np.mean(err[~inside]**2)) if (~inside).any() else None)))
        if j%10==0:print('TARGET',phase,chunk,j,tag,flush=True)
    save(OUT/f'{phase}/target_worker_{chunk}.json',dict(complete=True,cases=len(cases[chunk::chunks])))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--phase',default='external');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='select':select(a.phase)
    elif a.mode=='public':public(a.phase,a.chunk,a.chunks)
    else:target(a.phase,a.chunk,a.chunks)
