"""Re-evaluate all retained endpoint/sensitivity experiments under the final decoder."""
from completion_env import *
import argparse,traceback

def register():
    dst=OUT/'replay_contract.json'
    if dst.exists():return
    jobs=[];fc=read(HOUR/'contract.json')
    for ca in fc['cases']:
        sc,se,rep,b,wi=ca;tag=r.label(ca);w=fc['worlds'][wi]
        jobs.append(dict(suite='confirmation',id=tag,scene=sc,eps=float(w['eps']),block=b,predictor=se,repeat=rep,condition=fc['world_names'][wi],
            packet=str((HOUR/f'packets/{tag}.npz').relative_to(ROOT)),prediction=str((HOUR/f'results/{tag}.npz').relative_to(ROOT)),base_key='original',old_key='our',controls=wi in [0,3]))
    for i,j in enumerate(read(FOLLOW/'paper_suite/contract.json')['cases']):
        row=j['metadata'];sc=row['scene'];fam=j['family']
        jobs.append(dict(suite=fam,id=f'{i:05d}',scene=sc,eps=float(row['eps']),block=row['block'],predictor=row.get('seed'),repeat=0,
            condition=str(row.get('setting',row.get('condition',row.get('world','default')))),metadata=row,packet=j['packet'],prediction=j['prediction'],base_key=j['old_key'],
            old_prediction=str((FOLLOW/f'paper_suite/results/{i:05d}.npz').relative_to(ROOT)),old_key='our',controls=fam=='native'))
    for suite in ['scaling','transfer']:
        ct=read(FOLLOW/suite/'contract.json')
        for ca in ct['cases']:
            tag=r.label(ca)
            if suite=='scaling':
                sc,se,b,ci=ca;ep=float(ct['conditions'][ci]['eps']);cond=ct['conditions'][ci]['name'];rep=0
            else:
                group,se,rep,b,ep=ca;sc='beijing';cond=group
            jobs.append(dict(suite=suite,id=tag,scene=sc,eps=float(ep),block=b,predictor=se,repeat=rep,condition=cond,
                packet=str((FOLLOW/f'{suite}/packets/{tag}.npz').relative_to(ROOT)),prediction=str((FOLLOW/f'{suite}/results/{tag}.npz').relative_to(ROOT)),base_key='original',old_key='our',controls=False))
    for j in jobs:
        assert (ROOT/j['packet']).exists(),j['packet'];assert (ROOT/j['prediction']).exists(),j['prediction']
    # Inventory public trigger only; do not inspect any target metric for selection.
    trips=[]
    for j in jobs:
        pk=packet(ROOT/j['packet']);z=complete_input(j['scene'],pk)
        if gate(z).any():trips.append(dict(suite=j['suite'],id=j['id'],sites=int(gate(z).sum())))
    save(dst,dict(time=stamp(),jobs=jobs,counts=pd.Series([j['suite'] for j in jobs]).value_counts().to_dict(),tripped_inputs=trips,
        scope='Version-consistency replay, not independent confirmation. Reuse old Base on identical packets; recompute final auxiliary/fusion and selected strong controls. Endpoint public policies fixed from solver-completion. Budgets .5/2 preserve their inherited partner family, complete its solve, reselect affected GLS grids and refit public weight before targets.',
        presentation='Main 14-row table unchanged in lineup; internal development variants excluded. Full old predictions retained only for version audit.',
        independent_unit='Source/temporal block. Predictors and report repetitions nested, not additional independent environments.',
        safeguard='If any public trigger fires in these replay inputs, full context re-encoding is required; this decoder-only lane must not silently use stale context.',
        preserved=fingerprint(rt.PAPER),code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
    print('REGISTERED',len(jobs),'tripped',len(trips),flush=True)

def public_extra(ca):
    sc,se,b,ep=ca;tag=r.label(ca);dst=OUT/f'public_extra/{tag}.json'
    if dst.exists():return
    pk=packet(FOLLOW/f'calibration/packets/{tag}.npz');old=packet(FOLLOW/f'calibration/results/{tag}.npz');z=complete_input(sc,pk)
    prior=read(FOLLOW/'calibration/policies.json')['policies'][sc][str(ep)];vals={'Base':old['original'],'truth':old['truth']};diag={}
    with alteration(z):
        for cf in c.candidates(sc,'GLS'):
            name='GLS:'+cf['id'];vals[name],diag[name]=sv.solve_gls(sc,z,ep,cf)
        for cf in c.candidates(sc,'Scalar-D10'):
            name='Scalar:'+cf['id'];v,dg=c.scalar(z,ep,cf,'Scalar-D10');vals[name]=rt.bounded(v,z)
        if prior['partner']!='GLS':vals['auxiliary'],diag['auxiliary']=sv.fit(sc,z,ep,prior['partner'],prior['config'])
    arrays(dst.with_suffix('.npz'),**vals);save(dst,dict(case=ca,metrics={n:metrics(v,vals['truth']) for n,v in vals.items() if n!='truth'},diagnostics=diag))

def select_extra():
    dst=OUT/'public_policies.json'
    if dst.exists():return
    cs=read(FOLLOW/'calibration/contract.json')['cases'];pol={}
    for sc in r.SCENES:
        pol[sc]={}
        for ep in [.5,2.]:
            cases=[x for x in cs if x[0]==sc and x[-1]==ep];vals=[packet(OUT/f'public_extra/{r.label(x)}.npz') for x in cases]
            pick={}
            for name,prefix in [('GLS','GLS:'),('Scalar-D10','Scalar:')]:
                cf=min(c.candidates(sc,name),key=lambda cf:(np.mean([metrics(v[prefix+cf['id']],v['truth'])['rmse'] for v in vals]),cf['id']))
                pick[name]=dict(config=cf)
            prev=read(FOLLOW/'calibration/policies.json')['policies'][sc][str(ep)];an='GLS:'+pick['GLS']['config']['id'] if prev['partner']=='GLS' else 'auxiliary'
            cf=pick['GLS']['config'] if prev['partner']=='GLS' else prev['config']
            pick['primary']=dict(partner=prev['partner'],config=cf,**rt.choose_weight([v['Base'] for v in vals],[v[an] for v in vals],[v['truth'] for v in vals]))
            pol[sc][str(ep)]=pick
    save(dst,dict(time=stamp(),policies=pol,public_only=True,inherited_family_retained=True))

def job(j):
    dst=OUT/f'replay/{j["suite"]}/{j["id"]}.json'
    if dst.exists():return
    pk=packet(ROOT/j['packet']);old=packet(ROOT/j['prediction']);sc=j['scene'];ep=j['eps'];z=complete_input(sc,pk)
    assert not gate(z).any(),('Context fallback requires re-encoding',j['suite'],j['id'])
    tr=old['truth'] if 'truth' in old else pk['truth'];base=old[j['base_key']];pol=rules()[sc][str(ep)]
    start=time.perf_counter();preds,diag=solve(sc,z,ep,pol,base,controls=j['controls'])
    prev=packet(ROOT/j['old_prediction']) if 'old_prediction' in j else old
    preds['archived-002']=prev[j['old_key']]
    # Retain source references separately; main plots do not display intermediate variants.
    preds['Public forecast']=z['mu']
    std=pk.get('std',r.bounds(sc).get('std'))
    arrays(dst.with_suffix('.npz'),truth=tr,**preds)
    save(dst,dict(job=j,metrics={n:metrics(v,tr,std) for n,v in preds.items()},diagnostics=diag,seconds=time.perf_counter()-start,
        packet_sha=sha(ROOT/j['packet']),gate_fired=False,selected_policy=pol,old_base_reused_on_identical_packet=True))

def worker(mode,chunk,chunks):
    if mode=='public':jobs=read(FOLLOW/'calibration/contract.json')['cases'];fn=public_extra
    else:
        jobs=read(OUT/'replay_contract.json')['jobs'];fn=job
        if mode=='endpoints':jobs=[j for j in jobs if j['eps'] in [1.,4.]]
        elif mode=='budgets':jobs=[j for j in jobs if j['eps'] not in [1.,4.]]
        elif mode=='native':jobs=[j for j in jobs if j['suite']=='native']
    errors=[];beg=time.perf_counter()
    for i,j in enumerate(jobs[chunk::chunks]):
        try:fn(j)
        except Exception as exc:errors.append(dict(job=j,error=repr(exc),trace=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
        if (i+1)%10==0:print('REPLAY',mode,chunk,i+1,'/',len(jobs[chunk::chunks]),round(time.perf_counter()-beg),flush=True)
    save(OUT/f'workers/{mode}_{chunk}.json',dict(complete=not errors,errors=errors,cases=len(jobs[chunk::chunks]),seconds=time.perf_counter()-beg));assert not errors

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=12);a=ap.parse_args()
    if a.mode=='register':register()
    elif a.mode=='select':select_extra()
    else:worker(a.mode,a.chunk,a.chunks)
