"""Second revision: retain nullspace completion, reject the fixed public box.

The fixed-box candidate and all its negative results are preserved. The selected
mechanism was already a registered ablation; fresh data are now validation for
this choice and must not be called an independent confirmation of that choice.
"""
from core import *
from regression import weight,public_inputs,jobs,policy_for
import argparse
DEST=OUT/'anchor_revision'

def register():
    dst=DEST/'contract.json'
    if dst.exists():return
    save(dst,dict(created_utc=stamp(),reason='Fixed public box excludes legitimate new-source amplitudes: SML2010 oracle floor 3.141790. Reject universal k=4 bounds; retain only missing-direction prior and inherited physical limits.',
        primary=dict(strength=.25,hard=False,weight='Same public ridge rule; unguarded finite Base; original physical clipping and public numerical fallback only'),
        data_use='Selected after the fresh-source fixed-box evaluation; reuse preregistered Anchor-only outputs. These are validation/regression of the selected remedy, not new independent confirmation.',
        new_computation='96 original public cases and all 1800 original target cases; external 480 and fresh 464 reuse exactly the already registered Anchor-only predictions, with no refit or target tuning.',
        privacy='Same reports, deep predictor, complementary sensing and event epsilon.',
        preserved_fixed_box_report=sha(OUT/'report/repair.pdf'),core_sha=sha(Path(__file__).with_name('core.py'))))

def public(chunk,chunks):
    register()
    for case in jobs('original')[chunk::chunks]:
        dst=DEST/f'public/{r.label(case)}.json'
        if dst.exists():continue
        inp,base,truth=public_inputs('original',case);pol=policy_for('original',case)
        aux,diag=fit(inp,case[0],case[-1],pol,strength=.25,hard=False)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),Base=base,truth=truth,aux=aux)
        save(dst,dict(case=case,diagnostics=diag))
    print('ANCHOR PUBLIC',chunk,flush=True)

def select():
    dst=DEST/'policies.json'
    if dst.exists():return
    assert len(list((DEST/'public').glob('*.json')))==96
    assert not list((DEST/'target').glob('*'))
    policies={}
    for sc in r.SCENES:
        policies[sc]={}
        for ep in [1.,4.]:
            cs=[ca for ca in jobs('original') if ca[0]==sc and ca[-1]==ep]
            vs=[packet(DEST/f'public/{r.label(ca)}.npz') for ca in cs]
            policies[sc][str(ep)]=dict(inherited=policy_for('original',cs[0]),weight=weight([v['Base'] for v in vs],[v['aux'] for v in vs],[v['truth'] for v in vs]))
    save(dst,dict(frozen_utc=stamp(),policies=policies,core_sha=sha(Path(__file__).with_name('core.py'))))
    print('ANCHOR POLICY FROZEN',flush=True)

def target(chunk,chunks):
    policy=read(DEST/'policies.json');ct=read(r.OUT/'contract.json')
    for j,case in enumerate(r.cases()[chunk::chunks]):
        tag=r.label(case);dst=DEST/f'target/{tag}.json'
        if dst.exists():continue
        sc,se,b,condition=case;inp=r.infer_inputs(sc,packet(ROOT/ct['assets'][tag]['packet']));old=packet(r.OUT/f'results/{tag}.npz')
        ep=float(ct['worlds'][condition]['eps']);pol=policy['policies'][sc][str(ep)]
        aux,diag=fit(inp,sc,ep,pol['inherited'],strength=.25,hard=False)
        pred=np.clip(old['our']+pol['weight']*(aux-old['our']),inp['lo'][:,None,None],inp['hi'][:,None,None])
        assert np.isfinite(pred).all()
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=old['truth'],our=pred,auxiliary=aux)
        save(dst,dict(case=case,eps=ep,metrics=metrics(pred,old['truth'],r.bounds(sc)['std']),diagnostics=diag))
        if j%100==0:print('ANCHOR TARGET',chunk,j,flush=True)
    print('ANCHOR TARGET COMPLETE',chunk,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--phase',default='anchor');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='public':public(a.chunk,a.chunks)
    elif a.mode=='select':select()
    else:target(a.chunk,a.chunks)
