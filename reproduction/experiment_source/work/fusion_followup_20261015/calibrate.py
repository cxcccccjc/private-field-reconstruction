from followup_common import *
import argparse
import pandas as pd
PARTNERS=['GLS','Scalar-D10',t.METHOD,'previous_GLS','previous_NLL','candidate','candidate_NLL']
def configurations(sc,eps):
    # A fixed, public-source candidate library, selected before target runs.
    src=1. if eps<=1 else 4.;k=str(src)
    configs={}
    for name in PARTNERS:
        if name in ['GLS','Scalar-D10']:conf=read(d.c.OUT/'chosen.json')['policies'][sc][k][name]
        elif name==t.METHOD:conf=read(q.OUT/'controls_chosen.json')['policies'][sc][k][name]
        elif name.startswith('previous'):conf=read(r.x.OUT/'previous_chosen.json')['policies'][sc][k][name]
        else:conf=read(q.OUT/'chosen.json')['policies'][sc][k][name]
        configs[name]=conf
    return configs
def fit_candidate(sc,inp,eps,name,cfg):
    st=time.perf_counter()
    if name=='GLS':pred,diag=d.c.gls(sc,inp,eps,cfg)
    elif name=='Scalar-D10':pred,diag=d.c.scalar(inp,eps,cfg,name)
    else:pred,diag=r.fit_aux({k:inp[k] for k in u.ALLOWLIST},eps,dict(partner=name,config=cfg))
    pred=np.clip(pred,inp['lo'][:,None,None],inp['hi'][:,None,None])
    return pred,dict(seconds=time.perf_counter()-st,fit=diag)
def register():
    assert not (OUT/'calibration/contract.json').exists()
    cases=[[sc,se,b,ep] for sc in r.SCENES for se in [211,307] for b in range(8) for ep in [.5,2.]]
    save(OUT/'calibration/contract.json',dict(created_utc=stamp(),cases=cases,configurations={sc:{str(ep):configurations(sc,ep) for ep in [.5,2.]} for sc in r.SCENES},
        rule='New budgets .5 and2: same seven partner types; frozen source configs from eps1 and4 respectively. Refit weights and choose partner using preceding public cases only. Endpoints1/4 stay exactly frozen.',
        public_packets='Reuse preceding context from source public eps4; regenerate independent reports at requested epsilon and fixed N2048/rho.6.',
        objective='mean(e+a*d)^2+.05*mean(e^2)*a^2; closed-form weight clipped to[0,1]; min objective, lexical tie-break.',
        stability='At eps1/4, recompute public calibration on first2/4/6/8 and last2/4/6/8 public episodes; report partner and weight variability. Test effect is separately labeled sensitivity, never used for production selection.',
        source_sha=r.sha(__file__)))
    print('PUBLIC REGISTERED',len(cases),flush=True)
def run(chunk,chunks):
    cfg=read(OUT/'calibration/contract.json');ddc={}
    for j,case in enumerate(cfg['cases'][chunk::chunks]):
        sc,se,b,eps=case;key='_'.join(map(str,case));dst=OUT/f'calibration/results/{key}.json'
        if dst.exists():continue
        if sc not in ddc:ddc[sc]=p.scene_data(sc)
        dd=ddc[sc];ctx=packet(r.x.src('public',[sc,se,b,4.]))
        world=dict(N=2048,eps=eps,rho=.6,alpha=0.,attack='positive')
        es,cs,fs=[int(v) for v in np.random.SeedSequence([2026101511,r.SCENES.index(sc),se,b,int(eps*2)]).generate_state(3)]
        rec=p.draw_records(ctx['truth'],ctx['mu'],dd,world,es)
        pk,_=p.GENERALIZED_ENCODE(rec,ctx['mu'],dd,ctx['rad'][:,:,0],world,cs,'comp','residual')
        pk.update({k:ctx[k] for k in ['mu','pvar','errors','lo','hi']})
        st=time.perf_counter();old,diag=p.fitted_model(sc,*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],eps,list(pk['views']),pk['errors'],p.MODEL,alpha=0.,seed=fs,steps=160)
        old=np.clip(old,dd['lo'][:,None,None],dd['hi'][:,None,None]);preds={'original':old};diags={'original':dict(seconds=time.perf_counter()-st,fit=diag)}
        for name,cf in cfg['configurations'][sc][str(eps)].items():preds[name],diags[name]=fit_candidate(sc,pk,eps,name,cf)
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),truth=ctx['truth'],**preds)
        pdst=OUT/f'calibration/packets/{key}.npz';pdst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(pdst,**pk,truth=ctx['truth'])
        save(dst,dict(case=case,diagnostics=diags,metrics={k:metrics(v,ctx['truth']) for k,v in preds.items()}))
        print('PUBLIC',chunk,j,len(cfg['cases'][chunk::chunks]),key,flush=True)
    save(OUT/f'calibration/worker_{chunk}.json',dict(complete=True))
def choice(values):
    error=np.concatenate([(z['original']-z['truth']).ravel() for z in values]);mse=float(np.mean(error**2));rows=[]
    for name in PARTNERS:
        delta=np.concatenate([(z[name]-z['original']).ravel() for z in values]);den=float(np.mean(delta**2));cross=float(np.mean(error*delta))
        weight=float(np.clip(-cross/(den+.05*mse),0,1)) if den+.05*mse>0 else 0.
        obj=float(np.mean((error+weight*delta)**2)+.05*mse*weight**2)
        rows.append(dict(partner=name,weight=weight,public_objective=obj,original_mse=mse,cross=cross,disagreement=den))
    return min(rows,key=lambda z:(z['public_objective'],z['partner'])),rows
def select():
    cfg=read(OUT/'calibration/contract.json');pol=frozen()['policies'];scores=[];stability=[];sens=[]
    for sc in r.SCENES:
        for eps in [.5,2.]:
            vals=[packet(OUT/f'calibration/results/{"_".join(map(str,c))}.npz') for c in cfg['cases'] if c[0]==sc and c[3]==eps]
            pick,rows=choice(vals);pol[sc][str(eps)]=dict(pick,config=cfg['configurations'][sc][str(eps)][pick['partner']])
            scores.extend([dict(scene=sc,eps=eps,**z) for z in rows])
        for eps in [1.,4.]:
            vals={}
            for se in [211,307]:
                for b in range(8):
                    src=packet(r.x.OUT/'public_predictions'/f'{q.label([sc,se,b,eps])}.npz');tr=packet(r.x.src('public',[sc,se,b,eps]))['truth'];vals[se,b]=dict(src,original=src['our'],truth=tr)
            target=[]
            for phase in ['matched','extra','remaining']:
                for case in r.x.cases(phase):
                    if case[0]==sc and case[3]==eps:target.append((phase,case,packet(r.x.OUT/f'{phase}_results/{q.label(case)}.npz')))
            for side in ['first','last']:
                for n in [2,4,6,8]:
                    bs=list(range(n)) if side=='first' else list(range(8-n,8));pick,rows=choice([v for (se,b),v in vals.items() if b in bs]);stability.append(dict(scene=sc,eps=eps,side=side,blocks=n,**pick))
                    if n==8:assert abs(pick['weight']-pol[sc][str(eps)]['weight'])<1e-12 and pick['partner']==pol[sc][str(eps)]['partner']
                    for phase,case,z in target:
                        pred=z['our']+pick['weight']*(z[pick['partner']]-z['our'])
                        sens.append(dict(scene=sc,eps=eps,phase=phase,seed=case[1],block=case[2],side=side,calibration_blocks=n,method='our',**metrics(pred,z['truth'])))
                        sens.append(dict(scene=sc,eps=eps,phase=phase,seed=case[1],block=case[2],side=side,calibration_blocks=n,method='original',**metrics(z['our'],z['truth'])))
    save(OUT/'calibration/policies.json',dict(created_utc=stamp(),policies=pol,endpoint_policies_unchanged=True,new_budget_public_only=True))
    pd.DataFrame(scores).to_csv(OUT/'calibration/public_scores.csv',index=False)
    pd.DataFrame(stability).to_csv(OUT/'calibration/stability.csv',index=False)
    pd.DataFrame(sens).to_csv(OUT/'calibration/stability_test_sensitivity.csv',index=False)
    print('PUBLIC POLICIES SELECTED; STABILITY COMPLETE',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select()
    else:run(a.chunk,a.chunks)
