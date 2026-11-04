from followup_common import *
import argparse
s=d.c.s;h=s.h
BLOCKS=[2,18,33]
def register():
    assert not(OUT/'adaptive_attack/contract.json').exists()
    cases=[[sc,pr,b,wi] for sc in r.SCENES for pr in [101,211] for b in BLOCKS for wi in [0,3]]
    save(OUT/'adaptive_attack/contract.json',dict(created_utc=stamp(),cases=cases,malicious_fraction=.05,server_cap=.05,
        actor='Post-release aggregate observer colluding with fixed5% devices. Knows public context, frozen fusion rule and own category/group assignments. No honest raw observations or reference fields.',
        objective='Maximize/minimize mean released reconstruction at fixed query6 over channel/window. No true-error objective.',
        search='One coordinate pass across two cohorts,10 legal constant payload categories per cohort,high and low separately. Initialize high6/low7. Keep best output objective including initial. Forty full model oracle evaluations plus initial/clean calls per case. Query cost reported.',
        replacement='Only owned report contributions can change; identical group totals and legal ten-category alphabet.',
        scope='Empirical attack on declared finite candidate class, not a certified worst-case adversary. Offline postprocessing oracle does not request extra honest releases.',
        evaluation='original,our,auxiliary,Scalar-D10,independently selected GLS on the identical final attacked D10 counts; D6 remains in separate same-event strong comparison.',
        source_sha=r.sha(__file__),policy_sha=r.sha(HOUR/'contract.json')))
    print('ADAPTIVE ATTACK REGISTERED',len(cases),flush=True)
def infer(sc,pk,eps,seed,pol):
    old,diag=p.fitted_model(sc,*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],eps,list(pk['views']),pk['errors'],p.MODEL,alpha=.05,seed=seed,steps=160)
    old=np.clip(old,pk['lo'][:,None,None],pk['hi'][:,None,None]);aux,ad=r.fit_aux({k:pk[k] for k in u.ALLOWLIST},eps,pol)
    return dict(original=old,auxiliary=aux,our=old+pol['weight']*(aux-old)),dict(original=diag,auxiliary=ad)
def optimize(sc,inp,eps,seed,pol,own,direction):
    # API intentionally has no reference field, honest sensors or hidden activity.
    assert 'truth' not in inp
    shape=inp['counts'].shape[:-1];codes=np.full(shape,6 if direction=='high' else 7,int);sign=1 if direction=='high' else -1
    trials=[];calls=0;start=time.perf_counter();memo={}
    def evaluate(cc):
        nonlocal calls
        key=tuple(cc[0,0].tolist())
        if key in memo:return memo[key]
        counts,ledger=h.replace_own(inp['counts'],own,h._constant(own,cc))
        pred,diag=infer(sc,{**inp,'counts':counts},eps,seed,pol);calls+=1
        score=sign*float(pred['our'][:,:,6].mean())
        memo[key]=(score,pred,counts,ledger,diag)
        trials.append(dict(cohort_codes=list(key),objective=score));return memo[key]
    best=evaluate(codes)
    for g in range(2):
        chosen=codes.copy();winner=best
        for k in range(10):
            candidate=codes.copy();candidate[:,:,g]=k;res=evaluate(candidate)
            if res[0]>winner[0]+1e-12:winner=res;chosen=candidate
        codes=chosen;best=winner
    return best,dict(direction=direction,codes=codes[0,0].tolist(),calls=calls,seconds=time.perf_counter()-start,trials=trials,
        reference_truth_access=False,honest_raw_access=False,objective='signed mean prediction at fixed query6')
def run(chunk,chunks):
    cfg=read(OUT/'adaptive_attack/contract.json');fc=frozen();strong=read(ROOT/'outputs/strong_controls_public_pair_20261015/contract.json')['policies'];dc={}
    for j,case in enumerate(cfg['cases'][chunk::chunks]):
        sc,prior,b,wi=case;key='_'.join(map(str,case));done=OUT/f'adaptive_attack/results/{key}.json'
        if done.exists():continue
        source=f'{sc}_{prior}_0_{b}_{wi}';pk=packet(HOUR/f'packets/{source}.npz');world=fc['worlds'][wi];eps=world['eps'];pol=fc['policies'][sc][str(float(eps))]
        if sc not in dc:dc[sc]=p.scene_data(sc)
        dd=dc[sc];rec=p.draw_records(pk['truth'],pk['mu'],dd,world,int(pk['event_seed']))
        repro,off,worker=s.residual_encode(rec,pk['mu'],dd,pk['R'],world,int(pk['codec_seed']))
        assert np.array_equal(repro['counts'],pk['counts'])
        bad=h.bad_ids(len(pk['mu']),.05,h.stable_seed('fusion-adaptive-registered-20261015',sc,prior,b));own=h.own_reports(worker,bad)
        inp={k:pk[k] for k in u.ALLOWLIST+['pvar']};truth=pk['truth'];fitseed=int(pk['fit_seed']);rows={};allpred={'truth':truth};traces={}
        clean,_=infer(sc,inp,eps,fitseed,pol)
        for direction in ['high','low']:
            (score,preds,counts,ledger,diags),trace=optimize(sc,inp,eps,fitseed,pol,own,direction)
            ctrl={k:inp[k] for k in ['counts','mu','rad','centers','ng','views','pvar','errors']};ctrl['counts']=counts
            for method in ['Scalar-D10','GLS']:
                if method=='GLS':pred,diag=d.c.gls(sc,ctrl,eps,strong[sc][str(float(eps))][method])
                else:pred,diag=d.c.scalar(ctrl,eps,strong[sc][str(float(eps))][method],method)
                preds[method]=np.clip(pred,inp['lo'][:,None,None],inp['hi'][:,None,None])
            rows[direction]={}
            for name,pred in preds.items():
                rows[direction][name]=metrics(pred,truth)
                rows[direction][name].update(target_query_rmse=float(np.sqrt(np.mean((pred[:,:,6]-truth[:,:,6])**2))))
                if name in clean:rows[direction][name]['target_output_shift']=float((pred[:,:,6]-clean[name][:,:,6]).mean())
                allpred[direction+'_'+name]=pred
            allpred[direction+'_counts']=counts;traces[direction]=dict(**trace,ledger=ledger,diagnostics=diags)
        done.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(done.with_suffix('.npz'),**allpred)
        save(done,dict(case=case,eps=eps,metrics=rows,traces=traces,clean_metrics={k:metrics(v,truth) for k,v in clean.items()},no_reference_truth_in_attack=True))
        print('ADAPTIVE ATTACK',chunk,j,len(cfg['cases'][chunk::chunks]),key,flush=True)
    save(OUT/f'adaptive_attack/worker_{chunk}.json',dict(complete=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1);a=ap.parse_args()
    if a.mode=='register':register()
    else:run(a.chunk,a.chunks)
