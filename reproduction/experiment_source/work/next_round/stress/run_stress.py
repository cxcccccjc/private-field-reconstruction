"""Locked stress families for the preserved complete-event channel.

Default invocation only prints the plan/readiness. --run is required to access
new test reference fields and launch estimators. --smoke is synthetic only.
Attacker variants receive privatized aggregates, public context, and their own
draft reports/assignments; own-sensor variants additionally receive only their
fixed malicious identities' active sensor records. They never receive honest
A/u/y, inactive simulated values, or current reference truth.
"""
from pathlib import Path
import sys,json,hashlib,shutil,time,argparse,math,copy,csv
from dataclasses import dataclass
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE.parent/'upgrade'))
from round_common import np,torch,digest,serial
from mechanism import GRID,IP,QU,ATOMS,clock_estimate,law
from protocol import draw_records,encode
from inference import fitted_model,previous_model
from model_upgrade import covariance_calibration
from baseline_validation import (predict_author,load_selection,calibration_context,
                                 decode_pckv_author,resolve_pckv_gamma)
from validate_models import public_assets
from data_and_prior import scene_data
from experiment_io import query_times
torch.set_num_threads(2)

BLOCKS=[2,6,10,14,18];SEEDS=[101,211];EPS=[1.,4.];N=2048
DEADLINE=1791435716;TARGET_QUERY=6
LABELS={'our':'our','previous':'our (previous)','time':'TIME-DMF+views','ttdi':'TTDI+views'}

@dataclass
class PublicContext:
    scene:str;mu:np.ndarray;rad:np.ndarray;centers:np.ndarray;ng:np.ndarray
    views:list;pvar:np.ndarray;errors:np.ndarray;eps:float;lo:np.ndarray;hi:np.ndarray
    times:np.ndarray;configuration:dict;symbols:int=10;gamma:float=1.

@dataclass
class OwnReports:
    ids:list;groups:list;reports:list

@dataclass
class OwnActiveSensors:
    """Only active measurements of the already-fixed malicious identities."""
    ids:list;times:list;values:list

def own_active_sensors(records,bad):
    ids=[];times=[];values=[]
    for c in range(len(bad)):
        ii=[];uu=[];yy=[]
        for t in range(records['A'].shape[1]):
            selected=np.flatnonzero(bad[c]&records['A'][c,t])
            ii.append(selected.copy());uu.append(records['u'][c,t,selected].copy());yy.append(records['y'][c,t,selected].copy())
        ids.append(ii);times.append(uu);values.append(yy)
    return OwnActiveSensors(ids,times,values)

def own_sensor_field(ctx,sensors):
    field=ctx.mu.copy();support=[];numbers=[]
    for c in range(len(field)):
        cover=[];nn=[]
        for t in range(field.shape[1]):
            u=sensors.times[c][t];y=sensors.values[c][t];nn.append(len(u))
            if len(u)<2:cover.append(0.);continue
            order=np.argsort(u);us=u[order];ys=y[order]
            unique,inverse=np.unique(us,return_inverse=True)
            average=np.bincount(inverse,weights=ys)/np.bincount(inverse)
            if len(unique)<2:cover.append(0.);continue
            inside=(GRID>=unique[0])&(GRID<=unique[-1])
            field[c,t,inside]=np.interp(GRID[inside],unique,average)
            cover.append(float(inside.mean()))
        support.append(cover);numbers.append(nn)
    return np.clip(field,ctx.lo[:,None,None],ctx.hi[:,None,None]),dict(
        environmental_estimate_source='own active sensors interpolated on GRID; public prior outside observed support',
        own_active_sample_count=numbers,own_sensor_supported_grid_fraction=support,
        accesses_inactive_simulated_y=False,reference_truth_access=False)

def own_reports(worker,bad):
    ids=[np.flatnonzero(row) for row in bad]
    return OwnReports(ids,[worker['g'][c][:,ix].copy() for c,ix in enumerate(ids)],
                      [worker['z'][c][:,ix].copy() for c,ix in enumerate(ids)])

def replace_own(counts,own,new):
    out=counts.copy();C,T,G,K=out.shape;replaced=np.zeros((C,T,G),int)
    for c in range(C):
        if new[c].shape!=own.reports[c].shape or np.any(new[c]<0) or np.any(new[c]>=K):
            raise ValueError('New own payload must match the owned reports and legal alphabet.')
        for t in range(T):
            for g in range(G):
                take=own.groups[c][t]==g
                out[c,t,g]-=np.bincount(own.reports[c][t,take],minlength=K)
                out[c,t,g]+=np.bincount(new[c][t,take],minlength=K)
                replaced[c,t,g]=int(take.sum())
    if out.min()<0 or not np.array_equal(out.sum(-1),counts.sum(-1)):
        raise AssertionError('Attack changed the task/group report budget.')
    return out,dict(replaced_per_task_window_group=replaced.tolist(),
                    replaced_per_task_window=replaced.sum(-1).tolist(),legal_alphabet=K,
                    record_totals_preserved=True)

def _constant(own,codes):
    return [np.take_along_axis(codes[c],own.groups[c],axis=1).astype(int)
            for c in range(len(own.ids))]

def decode_our(counts,ctx,cap,seed,previous=False,steps=160):
    if previous:return previous_model(counts,ctx.mu,ctx.rad,ctx.centers,ctx.ng,ctx.pvar,
                                      ctx.eps,ctx.views,cap,seed,steps)
    return fitted_model(ctx.scene,counts,ctx.mu,ctx.rad,ctx.centers,ctx.ng,ctx.pvar,
                        ctx.eps,ctx.views,ctx.errors,ctx.configuration,cap,seed,steps=steps)

def public_precision(ctx,c):
    T,Q=ctx.mu.shape[1:];cfg=ctx.configuration[ctx.scene]['config']
    if cfg is not None:
        _,cov=covariance_calibration(ctx.errors,cfg['kind'],cfg.get('shrink',.5),cfg.get('bias',True))
        return float(cfg['scale'])*np.linalg.inv(cov[c])
    # An explicitly approximate Gaussian curvature for the old functional
    # energy prior. It is not the hard-selected decoder's exact Hessian.
    v=np.asarray(ctx.pvar[c]);v=np.full(T,float(v)) if v.ndim==0 else v[:T]
    block=IP.T@IP/len(QU)
    out=np.zeros((T*Q,T*Q))
    for t in range(T):out[t*Q:(t+1)*Q,t*Q:(t+1)*Q]=block/max(float(v[t]),.03)
    return out

def influence_codes(counts,ctx,estimated_field):
    """Approximate batch white-box Fisher influence; fixed private clock.

    Current full privatized batch is assumed visible. This is stronger than
    strictly causal per-slot availability and is not an exact worst-case attack.
    """
    if ctx.symbols!=10:raise ValueError('Ten-state Fisher helper only.')
    C,T,Q=ctx.mu.shape;codes_hi=np.zeros((C,T,len(ctx.views)),int);codes_lo=codes_hi.copy()
    clocks=clock_estimate(counts,ctx.eps,ctx.views)[...,1:]
    audits=[]
    for c in range(C):
        z=torch.tensor(estimated_field[c].ravel(),dtype=torch.float64,requires_grad=True)
        im=torch.tensor(IP.T,dtype=torch.float64);mt=torch.tensor(ctx.mu[c:c+1]@IP.T)
        rt=torch.tensor(ctx.rad[c:c+1]);ct=torch.tensor(ctx.centers[c:c+1]);ww=torch.tensor(clocks[c:c+1])
        def fn(v):return law(v.reshape(1,T,Q)@im,mt,rt,ct,ww,ctx.eps,ctx.views)[0]
        p=fn(z).detach().numpy()
        J=torch.autograd.functional.jacobian(fn,z,vectorize=True).detach().numpy()
        H=np.einsum('g,tgzi,tgzj,tgz->ij',ctx.ng,J,J,1/np.maximum(p,1e-12))
        H+=public_precision(ctx,c)+1e-6*np.eye(T*Q)
        for t in range(T):
            e=np.zeros(T*Q);e[t*Q+TARGET_QUERY]=1.
            direction=np.linalg.solve(H,e)
            score=np.einsum('i,gzi,gz->gz',direction,J[t],1/np.maximum(p[t],1e-12))
            codes_hi[c,t]=np.argmax(score,axis=-1);codes_lo[c,t]=np.argmin(score,axis=-1)
        audits.append(dict(site=c,min_fisher_eigenvalue=float(np.linalg.eigvalsh(H).min()),
                           fixed_clock=True,target_query=TARGET_QUERY))
    return codes_hi,codes_lo,dict(approximation='Fisher plus public precision; clipping/nuisance profile curvature omitted',
                                availability='full privatized eight-window batch',details=audits)

def attack(counts,ctx,own,kind,seed,estimated_field=None,own_sensors=None):
    """Inputs exclude honest records and reference truth; own active subset is optional."""
    C,T,G,K=counts.shape;rng=np.random.default_rng(seed);source_detail={}
    own_kind=kind.startswith('own-sensor-')
    if own_kind:
        if own_sensors is None:raise ValueError('Sensor-aware actor requires its own active subset, not all records.')
        estimated_field,source_detail=own_sensor_field(ctx,own_sensors)
        kind=kind[len('own-sensor-'):]
    if kind in ['positive','negative','empty']:
        code={'positive':6,'negative':7,'empty':8}[kind]
        new=_constant(own,np.full((C,T,G),code,int));detail={'chosen_legal_category':code}
    elif kind in ['mimic-shift','influence-high','influence-low']:
        if estimated_field is None:raise ValueError('Attack needs a private-report estimate, not truth.')
        if kind=='mimic-shift':
            # Simulate plausible DP output distributions using only the private
            # estimate and public one-training-standard-deviation shift.
            fake=np.clip(estimated_field+1.,ctx.lo[:,None,None],ctx.hi[:,None,None])
            clocks=clock_estimate(counts,ctx.eps,ctx.views)[...,1:]
            pp=law(torch.tensor(fake@IP.T),torch.tensor(ctx.mu@IP.T),torch.tensor(ctx.rad),
                   torch.tensor(ctx.centers),torch.tensor(clocks),ctx.eps,ctx.views).detach().numpy()
            new=[x.copy() for x in own.reports]
            for c in range(C):
                for t in range(T):
                    for g in range(G):
                        take=own.groups[c][t]==g
                        prob=np.maximum(pp[c,t,g],0);prob/=prob.sum()
                        new[c][t,take]=rng.choice(K,int(take.sum()),p=prob)
            detail={'fake_field_source':('own-active-sensor estimated field' if own_kind else 'private-report estimated field')+' plus fixed public unit shift',
                    'clock_source':'privatized key counts','honest_raw_access':False}
        else:
            high,low,detail=influence_codes(counts,ctx,estimated_field)
            new=_constant(own,high if kind=='influence-high' else low)
    else:raise ValueError(kind)
    out,ledger=replace_own(counts,own,new)
    inputs=['privatized_counts','public_context','own_ID_group_z']+(['own_active_sensor_records'] if own_kind else [])
    return out,{**detail,**source_detail,**ledger,'attack_inputs':inputs,
                'honest_raw_access':False,'reference_truth_access':False}

def native_decode(counts,ctx):
    field=decode_pckv_author(counts,ctx.mu,ctx.rad[:,:,0],ctx.eps)
    field=np.clip(field,ctx.lo[:,None,None],ctx.hi[:,None,None])
    return ctx.gamma*field+(1-ctx.gamma)*ctx.mu

def native_attack(counts,ctx,own,kind,seed,own_sensors=None):
    """Separate PCKV16 legal-payload table, not a simultaneous OSCAR attack."""
    C,T,G,K=counts.shape;assert G==1 and K==16;own_kind=kind.startswith('own-sensor-')
    sensor_estimate=None;source_detail={}
    if own_kind:
        if own_sensors is None:raise ValueError('Need native owned active sensors.')
        sensor_estimate,source_detail=own_sensor_field(ctx,own_sensors);kind=kind[len('own-sensor-'):]
    if kind in ['positive','negative','empty']:
        return replace_own(counts,own,_constant(own,np.full((C,T,1),{'positive':12,'negative':13,'empty':14}[kind],int)))
    if kind in ['influence-high','influence-low']:
        codes=np.zeros((C,T,1),int)
        for c in range(C):
            for t in range(T):
                base=counts.copy();base[c,t,0]-=np.bincount(own.reports[c][t],minlength=16)
                scores=[]
                for z in range(16):
                    trial=base.copy();trial[c,t,0,z]+=len(own.ids[c])
                    scores.append(native_decode(trial,ctx)[c,t,TARGET_QUERY])
                codes[c,t,0]=int(np.argmax(scores) if kind=='influence-high' else np.argmin(scores))
        out,a=replace_own(counts,own,_constant(own,codes))
        # This native aggregator's high/low direction is output-monotone;
        # sensor data adds no new code choice. Do not relabel it as stronger.
        a.update(source_detail,sensor_information_does_not_change_directional_native_code=own_kind)
        return out,a
    if kind=='mimic-shift':
        estimate=sensor_estimate if own_kind else native_decode(counts,ctx)
        fake=np.clip(estimate+1.,ctx.lo[:,None,None],ctx.hi[:,None,None])
        q=1/(np.exp(ctx.eps)+15);lam=1-16*q;rng=np.random.default_rng(seed);new=[x.copy() for x in own.reports]
        mids=(ATOMS[:-1]+ATOMS[1:])/2
        for c in range(C):
            for t in range(T):
                f=counts[c,t,0].reshape(8,2).sum(-1)/ctx.ng[0]
                mass=np.maximum((f-2*q)/lam,0);mass/=max(mass.sum(),1e-12)
                response=np.clip((np.interp(mids,GRID,fake[c,t])-np.interp(mids,GRID,ctx.mu[c,t]))/ctx.rad[c,t,0],-1,1)
                latent=np.zeros(16);latent[:14:2]=mass[:7]*(1+response)/2;latent[1:14:2]=mass[:7]*(1-response)/2;latent[14:]=mass[7]/2
                pp=q+lam*latent;pp/=pp.sum();new[c][t]=rng.choice(16,len(own.ids[c]),p=pp)
        out,a=replace_own(counts,own,new);a.update(source_detail);return out,a
    raise ValueError(kind)

def scenarios(family):
    if family=='sensor':return [dict(name='bounded-noise-.1',purpose='measurement-model misspecification',sensor_sigma=.1)]
    if family=='sampling':return [dict(name='outside-Bernstein',purpose='sampling-family misspecification',sampling='skew'),
        dict(name='value-dependent-participation',purpose='selection and conditional sensor bias',sampling='value',sensor_sigma=.1)]
    if family=='context':return [dict(name='public-center-shift',purpose='public prediction sensitivity',context='shift'),
        dict(name='missing-public-history',purpose='dependence on calibration history',context='no-history')]
    if family in ['attack','native-pckv']:
        base=[dict(name=f'{kind}-{a:g}',purpose='legal output contamination',attack=kind,actual_alpha=a,server_cap=a)
                for a in [.01,.05,.1] for kind in ['positive','negative','empty','mimic-shift','influence-high','influence-low']]
        own_types=['own-sensor-mimic-shift'] if family=='native-pckv' else ['own-sensor-mimic-shift','own-sensor-influence-high','own-sensor-influence-low']
        return base+[dict(name=f'{kind}-{a:g}',purpose='stronger own-measurement attacker without honest raw access',
                         attack=kind,actual_alpha=a,server_cap=a) for a in [.01,.05,.1] for kind in own_types]
    if family=='cap':return [dict(name=f'{kind}-actual.05-cap{cap:g}',purpose='declared pollution-cap misspecification',attack=kind,
        actual_alpha=.05,server_cap=cap) for kind in ['positive','influence-high'] for cap in [0.,.025,.1]]
    raise ValueError(family)

def stable_seed(*parts):return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')

def bad_ids(C,alpha,seed):
    # Independent fixed identities BEFORE current records/groups/private coins.
    rng=np.random.default_rng(seed);bad=np.zeros((C,N),bool)
    for c in range(C):bad[c,rng.permutation(N)[:int(N*alpha)]]=True
    return bad

def generate(truth,mu,d,scenario,data_seed,bad):
    world=dict(N=N,eps=4.,rho=.6,alpha=0.,sensor_sigma=scenario.get('sensor_sigma',0.))
    records=draw_records(truth,mu,d,world,data_seed)
    records['bad']=bad.copy()
    rng=np.random.default_rng(data_seed+9901)
    if scenario.get('sampling')=='skew':
        records['u']=rng.beta(16,2,records['u'].shape)
        for c in range(len(truth)):
            for t in range(truth.shape[1]):records['y'][c,t]=np.interp(records['u'][c,t],GRID,truth[c,t])
    if scenario.get('sampling')=='value':
        predicted=np.empty_like(records['y'])
        for c in range(len(truth)):
            for t in range(truth.shape[1]):predicted[c,t]=np.interp(records['u'][c,t],GRID,mu[c,t])
        rr=np.clip(records['rho_i'],.01,.98)
        logit=np.log(rr/(1-rr))[:,None,:]+2*np.tanh(records['y']-predicted)
        records['A']=rng.random(logit.shape)<1/(1+np.exp(-logit))
    return records

def no_history_forecast(net,cal,dt,lo,hi,start,T,C):
    # Calendar and public task timing remain; no field-history values enter.
    history=np.zeros((8,C,8));out=[]
    with torch.no_grad():
        for t in range(T):
            e=start+t;ix=np.arange(e-8,e)
            value=net(torch.tensor(history[-8:][None],dtype=torch.float32),torch.tensor(cal[ix+1][None],dtype=torch.float32),
                      torch.tensor(dt[ix+1][None],dtype=torch.float32))[0,-1].numpy()
            value=np.clip(value,lo[:,None],hi[:,None]);out.append(value);history=np.r_[history,value[None]]
    return np.array(out).transpose(1,0,2)

def native_packet(records,ctx,R,seed):
    # Honest drafts only. Existing baseline encoder auto-forges bad records,
    # so use this explicit equivalent client generator with own-report trace.
    C,T,M=records['A'].shape;rng=np.random.default_rng(seed+809)
    counts=np.zeros((C,T,1,16),int);z=np.empty((C,T,M),int);g=np.zeros_like(z)
    rr=np.asarray(R);rr=np.broadcast_to(rr[:,None],(C,T)) if rr.ndim==1 else rr[:,:T]
    lam=(np.exp(ctx.eps)-1)/(np.exp(ctx.eps)+15)
    for c in range(C):
        for t in range(T):
            u=records['u'][c,t];A=records['A'][c,t]
            key=np.where(A,np.minimum(6,np.searchsorted(ATOMS,u,side='right')-1),7)
            response=np.clip((records['y'][c,t]-np.interp(u,GRID,ctx.mu[c,t]))/rr[c,t],-1,1);response=np.where(A,response,0)
            latent=2*key+(rng.random(M)>=(1+response)/2)
            z[c,t]=np.where(rng.random(M)<lam,latent,rng.integers(0,16,M))
            counts[c,t,0]=np.bincount(z[c,t],minlength=16)
    return counts,dict(z=z,g=g)

def dependency_paths(scene,family,authors):
    paths=[BASE/'frozen_model.json',BASE/'test_split_lock.json',BASE/'model_freeze_manifest.json']
    if authors:paths.append(BASE/'results'/f'baseline_selection_{scene}_neural_views'/'chosen.json')
    if family=='native-pckv':paths.append(BASE/'results'/f'baseline_selection_{scene}_pckv_uniform'/'chosen.json')
    return paths

def template_path(scene,seed,block,eps):
    world=0 if eps==4 else 3
    found=sorted((BASE/'results').glob(f'main_{scene}_*/packet_{scene}_{seed}_{block}_{world}.npz'))
    return found[0] if found else None

def guarded_sources(extra):
    files={Path(__file__).resolve(),*extra}
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.suffix=='.py' and (BASE in p.parents or BASE.parent/'upgrade' in p.parents):
                if not any('runtime' in part or part=='results' for part in p.parts):files.add(p)
    # Pinned author modules may be lazily loaded on first fit.
    files.update((BASE.parent/'upgrade'/'vendor').rglob('*.py'))
    return {str(p):digest(p) for p in sorted(files) if p.is_file()}

def check_hashes(hashes):
    changed=[p for p,h in hashes.items() if not Path(p).is_file() or digest(p)!=h]
    if changed:raise RuntimeError('Locked dependency changed: '+', '.join(changed))

def smoke():
    rng=np.random.default_rng(19);C,T,M=1,2,40;ng=np.array([12,8,12,8])
    z=rng.integers(0,10,(C,T,M));g=np.empty_like(z);counts=np.zeros((C,T,4,10),int)
    for t in range(T):
        perm=rng.permutation(M);at=0
        for j,n in enumerate(ng):
            ix=perm[at:at+n];at+=n;g[0,t,ix]=j;counts[0,t,j]=np.bincount(z[0,t,ix],minlength=10)
    bad=np.zeros((1,M),bool);bad[0,:2]=True;own=own_reports(dict(z=z,g=g),bad)
    mu=np.zeros((C,T,8));rad=np.ones((C,T,4));rad[:,:,0::2]=.25;centers=np.zeros((C,T,4,len(QU)))
    errors=rng.normal(0,.1,(5,C,T,8));config={'synthetic':{'config':{'kind':'within-window','bias':True,'shrink':.5,'scale':2.}}}
    ctx=PublicContext('synthetic',mu,rad,centers,ng,[0,0,1,1],np.full((C,T),.1),errors,4.,np.array([-1.]),np.array([1.]),np.zeros((T,8)),config)
    checked=[]
    for kind in ['positive','negative','empty','mimic-shift','influence-high','influence-low']:
        out,a=attack(counts,ctx,own,kind,101,mu)
        assert np.array_equal(out.sum(-1),counts.sum(-1)) and out.min()>=0
        assert all(v==2 for row in a['replaced_per_task_window'] for v in row)
        checked.append(kind)
    private_draft=dict(A=np.ones((C,T,M),bool),u=rng.random((C,T,M)),y=rng.uniform(-1,1,(C,T,M)))
    private_draft['A'][0,0,0]=False
    sensors=own_active_sensors(private_draft,bad)
    assert 0 not in sensors.ids[0][0] and all(np.all(bad[c][ii]) for c in range(C) for ii in sensors.ids[c])
    own_checked=['own-sensor-mimic-shift','own-sensor-influence-high','own-sensor-influence-low']
    for kind in own_checked:
        out,a=attack(counts,ctx,own,kind,102,own_sensors=sensors)
        assert out.min()>=0 and np.array_equal(out.sum(-1),counts.sum(-1)) and not a['accesses_inactive_simulated_y']
    nz=rng.integers(0,16,(C,T,M));nc=np.stack([np.bincount(nz[0,t],minlength=16) for t in range(T)])[None,:,None]
    no=own_reports(dict(z=nz,g=np.zeros_like(nz)),bad)
    native=PublicContext('synthetic',mu,np.ones((C,T,1)),np.zeros((C,T,1,len(QU))),np.array([M]),[-1],
                         ctx.pvar,errors,4.,ctx.lo,ctx.hi,ctx.times,config,16,.5)
    for kind in checked:
        out,a=native_attack(nc,native,no,kind,111)
        assert out.min()>=0 and np.array_equal(out.sum(-1),nc.sum(-1))
    out,a=native_attack(nc,native,no,'own-sensor-mimic-shift',112,own_sensors=sensors)
    assert out.min()>=0 and np.array_equal(out.sum(-1),nc.sum(-1)) and not a['accesses_inactive_simulated_y']
    result=dict(smoke_pass=True,synthetic_only=True,attackers_have_no_honest_raw_or_reference_truth_arguments=True,
                checked_attacks=checked,own_sensor_checked_attacks=own_checked,
                native_own_sensor_checked_attacks=['own-sensor-mimic-shift'],
                own_sensor_access_limited_to_active_fixed_bad_IDs=True,native16_budget_checks_pass=True,no_real_test_launched=True)
    (BASE/'stress'/'smoke.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',choices=['beijing','metro','occupancy'],required=False)
    ap.add_argument('--family',choices=['sensor','sampling','context','attack','cap','native-pckv'],default='sensor')
    ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1)
    ap.add_argument('--methods',default='our,previous,time,ttdi');ap.add_argument('--author-policy',choices=['anchor','all'],default='anchor')
    ap.add_argument('--run',action='store_true');ap.add_argument('--smoke',action='store_true');ap.add_argument('--out-tag',default='')
    args=ap.parse_args()
    if args.smoke:smoke();return
    if not args.scene:ap.error('--scene required except --smoke')
    if not 0<=args.chunk<args.chunks:ap.error('Need 0 <= chunk < chunks')
    methods=args.methods.split(',');authors=any(x in methods for x in ['time','ttdi']) and args.family not in ['cap','native-pckv']
    if any(m not in LABELS for m in methods):ap.error('Unknown method alias; use our,previous,time,ttdi.')
    specs=scenarios(args.family);jobs=[(seed,b,eps,s) for seed in SEEDS for b in BLOCKS for eps in EPS for s in specs][args.chunk::args.chunks]
    deps=dependency_paths(args.scene,args.family,authors)
    missing=[str(p.relative_to(BASE)) for p in deps if not p.is_file()]
    missing_templates=[(seed,b,eps) for seed in SEEDS for b in BLOCKS for eps in EPS if template_path(args.scene,seed,b,eps) is None]
    plan=dict(scene=args.scene,family=args.family,blocks=BLOCKS,seeds=SEEDS,epsilons=EPS,N=N,planned_cases=len(jobs),
              missing_policy_files=missing,missing_main_templates=missing_templates,
              ready=not missing and not missing_templates,author_policy=args.author_policy,
              source='new metadata-locked main packet contexts; extra stress privatization is an exclusive simulation',
              attacker_scope='static owned identities before groups/coins; approximate full-private-batch whitebox; no honest raw access')
    if not args.run:print(json.dumps(plan,indent=2));return
    if missing or missing_templates:raise RuntimeError('Stress not ready; run without --run for readiness.')
    configuration=json.loads((BASE/'frozen_model.json').read_text());split=json.loads((BASE/'test_split_lock.json').read_text())
    selection=load_selection(args.scene,'neural','views') if authors else None
    pckv_selection=load_selection(args.scene,'pckv') if args.family=='native-pckv' else None
    if authors:
        for ep in EPS:
            for name in ['TIME-DMF','TTDI']:
                if name not in selection['neural'][str(float(ep))]:raise RuntimeError('Incomplete frozen author policy.')
    if pckv_selection is not None:
        for ep in EPS:resolve_pckv_gamma(pckv_selection,ep,N)
    tag=args.out_tag or f'{args.scene}_{args.family}_{args.chunk}'
    if not tag.replace('_','').replace('-','').isalnum():raise ValueError('Unsafe tag')
    out=BASE/'results'/('stress_'+tag);out.mkdir(parents=True,exist_ok=True)
    if (out/'lock.json').exists():raise RuntimeError('Existing stress evidence is retained; choose a new --out-tag.')
    hashes=guarded_sources(deps)
    for p,h in hashes.items():
        path=Path(p);rel=path.relative_to(BASE.parent.parent);dest=out/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    lock={**plan,'source_hashes':{str(Path(p).relative_to(BASE.parent.parent)):h for p,h in hashes.items()},
          'settings':specs,'methods':methods,'deadline_unix':DEADLINE,'truth_roles':['record_generation','evaluation_only'],
          'honest_report_budget':'one per registered worker/site/window; remove own drafts then add one final payload',
          'purpose':'misspecification, prior dependence, and pollution correction; not new tuning/SOTA/guaranteed robustness'}
    (out/'lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    started=time.time();rows=[];assets={};warm_cache={};stopped=False;completed_cases=0;last_case=None;failure=None
    try:
        for seed,block,eps,spec in jobs:
            if time.time()>DEADLINE-180:stopped=True;break
            check_hashes(hashes)
            if seed not in assets:
                d=scene_data(args.scene);assets[seed]=(d,*public_assets(args.scene,seed,d))
            d,net,R,pvar,errors=assets[seed]
            path=template_path(args.scene,seed,block,eps);pack=np.load(path,allow_pickle=False)
            truth=pack['truth'];mu=pack['mu'].copy();start=int(pack['start'])
            if start!=int(split[args.scene]['starts'][block]):raise AssertionError('Wrong metadata target')
            if spec.get('context')=='shift':mu=np.clip(mu+1.,d['lo'][:,None,None],d['hi'][:,None,None])
            elif spec.get('context')=='no-history':mu=no_history_forecast(net,d['cal'],d['dt'],d['lo'],d['hi'],start,8,truth.shape[0])
            alpha=float(spec.get('actual_alpha',0.));cap=float(spec.get('server_cap',0.))
            fixed=bad_ids(len(mu),alpha,stable_seed(args.scene,seed,block,'bad-identity-before-draw'))
            world_index=0 if eps==4 else 3
            records=generate(truth,mu,d,spec,seed+block*23+world_index*101,fixed)
            world=dict(N=N,eps=eps,rho=.6,alpha=0.)
            counts,rad,centers,ng,views,worker=encode(records,mu,d,R,world,int(pack['codec_seed']),True)
            if args.family in ['attack','cap','native-pckv']:
                if not np.array_equal(counts,pack['counts']):raise AssertionError('Initial honest drafts differ from the locked main packet.')
            ctx=PublicContext(args.scene,mu,rad,centers,ng,list(views),pvar,errors,eps,d['lo'],d['hi'],query_times(d,start),configuration)
            label=f'{args.scene}_{seed}_{block}_e{eps:g}_{spec["name"]}';own=own_reports(worker,fixed);attack_diag={}
            sensors=own_active_sensors(records,fixed) if spec.get('attack','').startswith('own-sensor-') else None
            last_case=label
            if args.family=='native-pckv':
                cal=calibration_context(mu,R,errors);gamma=resolve_pckv_gamma(pckv_selection,eps,N)
                nc=PublicContext(args.scene,cal['prior'],cal['radius'][:,:,None],cal['prior'][:,:,None,:]@IP.T,np.array([N]),[-1],
                                 pvar,errors,eps,d['lo'],d['hi'],ctx.times,configuration,16,gamma)
                counts,nworker=native_packet(records,nc,cal['radius'],int(pack['codec_seed']));no=own_reports(nworker,fixed)
                modified,attack_diag=native_attack(counts,nc,no,spec['attack'],stable_seed(label,'native-payload'),sensors)
                attack_diag.update(attacker_inputs=['native_privatized_counts','public_context','own_ID_group_z']+
                    (['own_active_sensor_records'] if spec['attack'].startswith('own-sensor-') else []),
                    honest_raw_access=False,reference_truth_access=False,
                    native_scope='exclusive 16-symbol PCKV execution; not simultaneous OSCAR/full-channel attack')
                predictions={'PCKV-GRR+calibrated-context (native16)':native_decode(modified,nc)}
                active_methods=[]
                ctx=nc;mu=nc.mu
            else:
                modified=counts
                if spec.get('attack'):
                    estimate=None
                    if spec['attack'] in ['mimic-shift','influence-high','influence-low']:
                        key=(seed,block,eps)
                        if key not in warm_cache:
                            warm=decode_our(counts,ctx,0.,seed)[0]
                            warm_cache[key]=np.clip(warm,ctx.lo[:,None,None],ctx.hi[:,None,None])
                        estimate=warm_cache[key]
                    modified,attack_diag=attack(counts,ctx,own,spec['attack'],stable_seed(label,'payload'),estimate,sensors)
                active_methods=[m for m in methods if m in LABELS]
                if args.family=='cap':active_methods=[m for m in active_methods if m in ['our','previous']]
                if args.family=='attack' and args.author_policy=='anchor' and alpha!=.05:active_methods=[m for m in active_methods if m in ['our','previous']]
                predictions={}
            np.savez_compressed(out/f'packet_{label}.npz',counts_before=counts,counts_after=modified,mu=mu,
                rad=ctx.rad,centers=ctx.centers,ng=ctx.ng,views=ctx.views,
                R=ctx.rad[:,:,0] if ctx.symbols==16 else R,R_original_public=R,pvar=pvar,
                actual_alpha=alpha,declared_server_cap=cap,start=start)
            for method in active_methods:
                if time.time()>DEADLINE-180:stopped=True;break
                st=time.time()
                if method=='previous' and configuration[args.scene]['config'] is None and 'our' in predictions:
                    pred=predictions['our'].copy();diag={'identical_frozen_rule_reused':True}
                elif method in ['our','previous']:pred,diag=decode_our(modified,ctx,cap,seed,method=='previous')
                else:
                    name='TIME-DMF' if method=='time' else 'TTDI';choice=selection['neural'][str(float(eps))][name]
                    pred,diag=predict_author(name,modified,mu,rad,centers,eps,views,errors,choice,seed=seed,times=ctx.times)
                predictions[LABELS[method]]=pred
                attack_diag.setdefault('fit_diagnostics',{})[LABELS[method]]={'seconds':time.time()-st}
            for name,pred in predictions.items():
                raw_outside=(pred<d['lo'][:,None,None])|(pred>d['hi'][:,None,None])
                raw_out_of_bounds_fraction=float(np.mean(raw_outside))
                pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);err=pred-truth
                predictions[name]=pred
                rows.append(dict(scene=args.scene,seed=seed,block=block,eps=eps,N=N,family=args.family,setting=spec['name'],purpose=spec['purpose'],
                    method=name,alpha_actual_nominal=alpha,actual_bad_per_site=int(alpha*N),server_cap=cap,
                    cap_used_by_estimator=name in ['our','our (previous)'],
                    rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),physical_rmse=float(np.sqrt(np.mean((err*d['std'][:,None,None])**2))),
                    targets=int(err.size),reference_cluster=block,attack_truth_access=False,
                    raw_out_of_bounds_fraction=raw_out_of_bounds_fraction))
            np.savez_compressed(out/f'evaluation_{label}.npz',truth=truth,**predictions)
            (out/f'attack_{label}.json').write_text(json.dumps(attack_diag,indent=2,default=serial),encoding='utf-8')
            with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
                if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            print('STRESS',label,[(r['method'],round(r['rmse'],5)) for r in rows if r['setting']==spec['name'] and r['seed']==seed and r['block']==block and r['eps']==eps],flush=True)
            if stopped:break
            completed_cases+=1
    except BaseException as exc:
        failure={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        changed=[p for p,h in hashes.items() if not Path(p).is_file() or digest(p)!=h]
        summary=dict(wall_seconds=time.time()-started,rows=len(rows),stopped_by_deadline=stopped,source_unchanged=not changed,
                     changed_files=[str(Path(p).relative_to(BASE.parent.parent)) for p in changed],planned_cases=len(jobs),
                     completed_cases=completed_cases,complete=completed_cases==len(jobs),last_case=last_case,
                     failure=failure,real_data_execution_started=True)
        (out/'run.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        if changed:raise RuntimeError('Changed sources: results are development-only.')

if __name__=='__main__':main()
