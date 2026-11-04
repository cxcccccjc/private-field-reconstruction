"""Finite adaptive report-replacement attack on the final frozen complete method."""
from completion_env import *
import argparse,traceback
import external as ex
from experiment_io import query_times
s=rt.s.d.c.s;h=s.h
def register():
    dst=OUT/'adaptive/contract.json'
    if dst.exists():return
    old=read(FOLLOW/'adaptive_attack/contract.json')
    save(dst,dict(time=stamp(),cases=old['cases'],malicious_fraction=.05,
        actor=old['actor'],search=old['search'],replacement=old['replacement'],
        objective=old['objective'],scope=old['scope'],
        model='Frozen final complete reconstruction; same final Base path as all other new experiments (alpha=0). Attack contamination is fixed at5%; it is not revealed to an oracle-tuned decoder.',
        comparisons=['our','GLS','Scalar-D10','TIME-DMF','TTDI'],no_target_in_search=True,
        code_sha=sha(Path(__file__))))
def infer(sc,pk,ep,seed,rule):
    bb,bd=rt.s.base_fit(sc,pk,ep,seed)
    pred,dg=solve(sc,pk,ep,rule,bb)
    return pred,dict(Base=bd,auxiliary=dg)
def optimize(sc,inp,ep,seed,rule,own,direction):
    assert 'truth' not in inp
    shape=inp['counts'].shape[:-1];codes=np.full(shape,6 if direction=='high' else 7,int);sign=1 if direction=='high' else -1
    trials=[];memo={};beg=time.perf_counter()
    def evaluate(cc):
        key=tuple(cc[0,0].tolist())
        if key in memo:return memo[key]
        counts,ledger=h.replace_own(inp['counts'],own,h._constant(own,cc))
        assert np.array_equal(counts.sum(-1),inp['counts'].sum(-1)) and np.all(counts>=0)
        preds,diag=infer(sc,{**inp,'counts':counts},ep,seed,rule)
        score=sign*float(preds['our'][:,:,6].mean())
        memo[key]=(score,preds,counts,ledger,diag);trials.append(dict(codes=list(key),objective=score))
        return memo[key]
    best=evaluate(codes)
    for g in range(2):
        chosen=codes.copy();winner=best
        for k in range(10):
            cc=codes.copy();cc[:,:,g]=k;res=evaluate(cc)
            if res[0]>winner[0]+1e-12:winner=res;chosen=cc
        codes=chosen;best=winner
    return best,dict(direction=direction,codes=codes[0,0].tolist(),calls=len(memo),seconds=time.perf_counter()-beg,trials=trials,reference_access=False)
DATA={}
def job(ca):
    dst=OUT/f'adaptive/target/{r.label(ca)}.json'
    if dst.exists():return
    sc,se,b,wi=ca;pk=packet(HOUR/f'packets/{sc}_{se}_0_{b}_{wi}.npz');w=read(HOUR/'contract.json')['worlds'][wi];ep=float(w['eps']);rule=rules()[sc][str(ep)]
    if sc not in DATA:DATA[sc]=p.scene_data(sc)
    dd=DATA[sc];rec=p.draw_records(pk['truth'],pk['mu'],dd,w,int(pk['event_seed']))
    repro,off,worker=s.residual_encode(rec,pk['mu'],dd,pk['R'],w,int(pk['codec_seed']))
    assert np.array_equal(repro['counts'],pk['counts'])
    inp=complete_input(sc,pk);assert not gate(inp).any()
    bad=h.bad_ids(len(pk['mu']),.05,h.stable_seed('fusion-adaptive-registered-20261015',sc,se,b));own=h.own_reports(worker,bad)
    seed=int(pk['fit_seed']);clean,_=infer(sc,inp,ep,seed,rule);preds={'truth':pk['truth']};rows={};traces={}
    auth=read(ROOT/'outputs/residual_author_public_selection_20261013/chosen.json')['policies'][sc][str(ep)]
    for direction in ['high','low']:
        (_,vv,counts,ledger,diag),trace=optimize(sc,inp,ep,seed,rule,own,direction)
        atk={**inp,'counts':counts};vv,ctrl=solve(sc,atk,ep,rule,vv['Base'],controls=True)
        for name in ['TIME-DMF','TTDI']:
            v,_=ex.predict_author(name,counts,inp['mu'],inp['rad'],inp['centers'],ep,list(inp['views']),inp['errors'],auth[name],seed=seed,times=query_times(dd,int(pk['start'])))
            vv[name]=rt.bounded(v,inp)
        rows[direction]={}
        for name,v in vv.items():
            rows[direction][name]=metrics(v,pk['truth'],dd['std']);rows[direction][name]['target_query_rmse']=float(np.sqrt(np.mean((v[:,:,6]-pk['truth'][:,:,6])**2)))
            if name in clean:rows[direction][name]['target_output_shift']=float((v[:,:,6]-clean[name][:,:,6]).mean())
            preds[direction+'_'+name]=v
        preds[direction+'_counts']=counts;traces[direction]=dict(**trace,ledger=ledger,diagnostics=diag,controls=ctrl)
    arrays(dst.with_suffix('.npz'),**preds)
    save(dst,dict(case=ca,eps=ep,metrics=rows,traces=traces,clean_metrics={k:metrics(v,pk['truth']) for k,v in clean.items()},finite_search=True))
def work(chunk,chunks):
    cs=read(OUT/'adaptive/contract.json')['cases'];errs=[];beg=time.perf_counter()
    for i,ca in enumerate(cs[chunk::chunks]):
        try:job(ca)
        except Exception as exc:errs.append(dict(case=ca,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errs[-1],flush=True)
        print('ADAPTIVE FINAL',chunk,i+1,'/',len(cs[chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(OUT/f'workers/adaptive_{chunk}.json',dict(complete=not errs,errors=errs,seconds=time.perf_counter()-beg));assert not errs
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=4);a=ap.parse_args()
    if a.mode=='register':register()
    else:work(a.chunk,a.chunks)
