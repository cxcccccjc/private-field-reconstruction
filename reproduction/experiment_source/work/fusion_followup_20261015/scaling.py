from followup_common import *
import argparse
CONDITIONS=[dict(name='N1024-e1',N=1024,eps=1.,rho=.6,range_scale=1.),dict(name='N1024-e4',N=1024,eps=4.,rho=.6,range_scale=1.),
    dict(name='sparse-low-budget',N=512,eps=1.,rho=.1,range_scale=1.),dict(name='dense-high-budget',N=4096,eps=4.,rho=.9,range_scale=1.)]
CONDITIONS += [dict(name=f'range-{factor}-e{ep:g}',N=2048,eps=ep,rho=.6,range_scale=factor) for factor in [.5,2.] for ep in [1.,4.]]
BLOCKS=[0,4,8,12,16,20,24,28,32,37]
def register():
    assert not (OUT/'scaling/contract.json').exists();cases=[[sc,pr,b,i] for b in BLOCKS for sc in r.SCENES for pr in [101,211] for i in range(len(CONDITIONS))]
    save(OUT/'scaling/contract.json',dict(created_utc=stamp(),conditions=CONDITIONS,cases=cases,
        scope='Complete missing N1024, two prespecified joint difficult/easy conditions, and acquisition-radius saturation sensitivity. Reports and original/new inference are paired.',
        radius='Same scaled radius at client and server; source fusion policies fixed, no target adaptation. Records independent of radius.',
        methods=['original','our','auxiliary'],source_sha=r.sha(__file__)))
    print('SCALING REGISTERED',len(cases),flush=True)
def run(chunk,chunks):
    cfg=read(OUT/'scaling/contract.json');fc=frozen();dc={}
    for j,case in enumerate(cfg['cases'][chunk::chunks]):
        sc,pr,b,ci=case;condition=cfg['conditions'][ci];key='_'.join(map(str,case));dst=OUT/f'scaling/results/{key}.json'
        if dst.exists():continue
        ctx=packet(HOUR/f'contexts/{sc}_{pr}_{b}.npz')
        if sc not in dc:dc[sc]=p.scene_data(sc)
        dd=dc[sc];world={k:condition[k] for k in ['N','eps','rho']};world.update(alpha=0.,attack='positive')
        # Shared latent/random uniforms for each radius pair at a given budget.
        rngid=ci if ci<4 else 4+(ci-4)%2
        es,cs,fs=[int(v) for v in np.random.SeedSequence([2026101517,r.SCENES.index(sc),pr,b,rngid]).generate_state(3)]
        rec=p.draw_records(ctx['truth'],ctx['mu'],dd,world,es);rad=ctx['R']*condition['range_scale']
        pk,off=p.GENERALIZED_ENCODE(rec,ctx['mu'],dd,rad,world,cs,'comp','residual');pk.update({k:ctx[k] for k in ['mu','pvar','errors','lo','hi']})
        eps=world['eps'];old,diag=p.fitted_model(sc,*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],eps,list(pk['views']),pk['errors'],p.MODEL,alpha=0.,seed=fs,steps=160)
        old=np.clip(old,dd['lo'][:,None,None],dd['hi'][:,None,None]);pol=fc['policies'][sc][str(float(eps))]
        aux,ad=r.fit_aux({k:pk[k] for k in u.ALLOWLIST},eps,pol);new=old+pol['weight']*(aux-old);preds=dict(original=old,our=new,auxiliary=aux)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=ctx['truth'],**preds)
        pdst=OUT/f'scaling/packets/{key}.npz';pdst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(pdst,**{k:pk[k] for k in u.ALLOWLIST+['pvar']},truth=ctx['truth'],event_seed=es,codec_seed=cs)
        save(dst,dict(case=case,condition=condition,metrics={k:metrics(v,ctx['truth']) for k,v in preds.items()},diagnostics=dict(original=diag,auxiliary=ad),
            saturation_fraction=float(off['saturated_events'].sum()/max(1,off['active_events'].sum()))))
        if j%20==0:print('SCALING',chunk,j,len(cfg['cases'][chunk::chunks]),flush=True)
    save(OUT/f'scaling/worker_{chunk}.json',dict(complete=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    else:run(a.chunk,a.chunks)
