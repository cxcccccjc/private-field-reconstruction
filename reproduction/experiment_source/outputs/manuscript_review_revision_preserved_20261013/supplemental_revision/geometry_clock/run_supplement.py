"""Predeclared complete-block geometry, shape intervention, and clock controls.

Existing assets are read-only. Current target/reference fields are accepted only
by the protected acquisition simulator and offline evaluator, never fit_packet.
Oracle group clock is passed only to an explicitly named evaluation ablation.
"""
from pathlib import Path
import os,sys,json,csv,hashlib,time,argparse,types,inspect
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
SNAP=ROOT/'outputs/manuscript_20261012/primary_artifact/project'
ROUND=SNAP/'work/next_round'; UPGRADE=SNAP/'work/upgrade'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.path[:0]=[str(ROOT/'work/proposal/runtime'),str(ROOT/'work/proposal/lp_runtime_v117'),str(ROOT/'work/upgrade/runtime_portable'),str(ROOT/'work/upgrade/runtime_real'),str(ROUND)]
from round_common import np,torch
from validate_models import WORLDS
from data_and_prior import scene_data
from protocol import draw_records,encode
from inference import fitted_model
from mechanism import GRID,IP,QU,QW,PBI,CUTS,ATOMS,clock_estimate,fit,law,NODAL_GRID,NODAL_Q
from model_upgrade import map_fit,covariance_calibration
import fine_channel
torch.set_num_threads(2)
SEEDS=[101,211,307]; C2SEEDS=[101,211]; WORLD_IDS=[0,3,4,5]
ARMS=['comp_mixed','single_mixed','direct_mixed','comp_residual','single_residual','direct_residual','comp_mixed_rankone']
FROZEN=json.loads((ROUND/'frozen_model.json').read_text())
SPLIT=json.loads((ROUND/'test_split_lock.json').read_text())

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jsonsave(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
def writecsv(p,rows):
    if not rows:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def primary(scene,s,b,w):
    pp=list((ROUND/'results').glob(f'main_{scene}_*/packet_{scene}_{s}_{b}_{w}.npz'))
    assert len(pp)==1,(scene,s,b,w,len(pp))
    with np.load(pp[0],allow_pickle=False) as z:p={k:z[k] for k in z.files}
    assert int(p['start'])==SPLIT[scene]['starts'][b]
    pred=pp[0].with_name(pp[0].name.replace('packet_','predictions_'))
    with np.load(pred,allow_pickle=False) as z:cached=z['our']
    return p,cached,pp[0]

def generalized_encode(records,mu,d,R,world,coins,geometry,branch):
    C,T,N=records['A'].shape
    if branch=='mixed':
        views=[0,0,1,1] if geometry=='comp' else [0,0]
        ratios=[.3,.2,.3,.2] if geometry=='comp' else [.6,.4]
        residual=[g%2==0 for g in range(len(views))]
    else:
        views=[0,1] if geometry=='comp' else [0]
        ratios=[.5,.5] if geometry=='comp' else [1.]
        residual=[True]*len(views)
    K=7 if geometry=='direct' else 4;D=2*(K+1)
    cuts=[ATOMS,ATOMS] if geometry=='direct' else CUTS
    G=len(views);ng=np.array([int(N*x) for x in ratios]);ng[-1]=N-sum(ng[:-1])
    rr=np.asarray(R);rr=np.broadcast_to(rr[:,None],(C,T)) if rr.ndim==1 else rr[:,:T]
    m0=(d['lo']+d['hi'])/2;Bv=(d['hi']-d['lo'])/2
    centers=np.stack([mu@IP.T if residual[g] else np.broadcast_to(m0[:,None,None],(C,T,len(QU))) for g in range(G)],axis=2)
    rad=np.stack([rr if residual[g] else np.broadcast_to(Bv[:,None],(C,T)) for g in range(G)],axis=2)
    counts=np.zeros((C,T,G,D),dtype=np.int64);groups=np.empty((C,T,N),dtype=np.int16)
    h_all=np.zeros((C,T,G,5));h_honest=h_all.copy();saturation=np.zeros((C,T,G));active_count=saturation.copy()
    rng=np.random.default_rng(coins+321);lam=(np.exp(world['eps'])-1)/(np.exp(world['eps'])+D-1)
    for c in range(C):
        for t in range(T):
            perm=rng.permutation(N);cursor=0
            for g,v in enumerate(views):
                ix=perm[cursor:cursor+ng[g]];cursor+=ng[g];groups[c,t,ix]=g
                u=records['u'][c,t,ix];active=records['A'][c,t,ix]
                key=np.where(active,np.minimum(K-1,np.searchsorted(cuts[v],u,side='right')-1),K)
                center=np.interp(u,GRID,mu[c,t]) if residual[g] else m0[c]
                raw=(records['y'][c,t,ix]-center)/rad[c,t,g]
                active_count[c,t,g]=active.sum();saturation[c,t,g]=np.sum(active & (abs(raw)>=1))
                r=np.where(active,np.clip(raw,-1,1),0)
                latent=2*key+np.where(rng.random(len(ix))<(1+r)/2,0,1)
                z=np.where(rng.random(len(ix))<lam,latent,rng.integers(0,D,len(ix)))
                bad=records['bad'][c,ix]
                if world['alpha']:z[bad]=12 if geometry=='direct' else 6
                counts[c,t,g]=np.bincount(z,minlength=D)
                pop=records['rho_i'][c,ix,None]*records['a'][c,ix]
                allmass=pop.mean(0);hmass=pop[~bad].mean(0)
                h_all[c,t,g]=np.r_[1-allmass.sum(),allmass]
                h_honest[c,t,g]=np.r_[1-hmass.sum(),hmass]
    assert np.all(counts.sum(-1)==ng[None,None,:])
    return dict(counts=counts,rad=rad,centers=centers,ng=ng,views=np.array(views),symbols=D),dict(
        assignment=groups,clock_expected_all=h_all,clock_expected_honest=h_honest,
        saturated_events=saturation,active_events=active_count,branch_residual=np.array(residual))

def fit_packet(scene,p,context,world,seed,rankone=False,oracle=None):
    assert 'truth' not in p and 'truth' not in context
    counts=p['counts'];mu=context['mu'];rad=p['rad'];centers=p['centers'];ng=p['ng'];views=list(p['views'])
    eps=world['eps'];alpha=world['alpha'];pv=context['pvar'];errors=context['errors'];symbols=p['symbols']
    if oracle is None and not rankone:
        return fitted_model(scene,counts,mu,rad,centers,ng,pv,eps,views,errors,FROZEN,alpha,seed,symbols=symbols)
    cfg=FROZEN[scene]['config']
    if cfg is None:
        if oracle is not None:
            # Isolated executable copy of frozen mechanism; only the clock
            # estimator is replaced by expected registered-cohort population h.
            source=(UPGRADE/'mechanism.py').read_text(encoding='utf-8')
            module=types.ModuleType('oracle_evaluation');exec(compile(source,'oracle_evaluation','exec'),module.__dict__)
            module.clock_estimate=lambda *args:oracle.copy()
            return module.adaptive_fit(counts,mu,rad,centers,ng,pv,eps,views,alpha,steps=160,maxrank=7,seed=seed)
        fn=fit if symbols==10 else fine_channel.fit
        return fn(counts,mu,rad,centers,ng,pv,eps,views,rank=1,alpha=alpha,steps=160,basis='nodal',clock_cut=alpha<=0)
    mean,cov=covariance_calibration(errors,cfg['kind'],cfg.get('shrink',.5),cfg.get('bias',True))
    source=inspect.getsource(map_fit)
    env=dict(map_fit.__globals__)
    if symbols==16:env.update(law=fine_channel.law,clock_estimate=fine_channel.clock_estimate)
    if oracle is not None:env['clock_estimate']=lambda *args:oracle.copy()
    if rankone:
        # Same mean, covariance, normalization, 160 Adam steps, lr, robust
        # likelihood and bounds. Restrict delta to a constant per window only.
        source=source.replace('delta=nn.Parameter(torch.zeros_like(base) if init is None else torch.as_tensor(init-mu-mean,dtype=dtype))',
            'delta=nn.Parameter(torch.zeros((*base.shape[:-1],1),dtype=dtype))')
        source=source.replace("delta.copy_(torch.clamp(base+delta,min=lo,max=hi)-base)",
            "delta.copy_(torch.maximum(torch.minimum(delta,(hi-base).amin(-1,keepdim=True)),(lo-base).amax(-1,keepdim=True)))")
        source=source.replace('flat=delta.reshape(C,T*Q)','flat=delta.expand(C,T,Q).reshape(C,T*Q)')
    exec(compile(source,'restricted_or_oracle_map','exec'),env)
    return env['map_fit'](counts,mu,rad,centers,ng,eps,views,mean,cov,alpha,cfg['scale'],steps=160,
        bounds=(np.asarray(FROZEN[scene]['physical_lo']),np.asarray(FROZEN[scene]['physical_hi'])),covariance_kind=cfg['kind'])

def projection(geometry):
    # A common known uniform clock defines the comparison subspace. Estimation
    # still uses private group clocks. This avoids artificial rank8 from tiny
    # heterogeneous population-clock differences in offline evaluation.
    rows=[]; cuts=[ATOMS] if geometry=='direct' else CUTS if geometry=='comp' else [CUTS[0]]
    for cut in cuts:
        bins=np.minimum(len(cut)-2,np.searchsorted(cut,QU,side='right')-1)
        for j in range(len(cut)-1):rows.append((QW*(bins==j))@IP)
    design=np.array(rows);_,s,v=np.linalg.svd(design,full_matrices=False)
    rank=int(np.sum(s>1e-10*s[0]));return v[:rank].T@v[:rank],design,s,rank
PCOMP,DCOMP,SCOMP,RCOMP=projection('comp');PSINGLE,DSINGLE,SSINGLE,RSINGLE=projection('single')
PEXTRA=PCOMP-PSINGLE

def public_thresholds(errors):
    shape=np.sqrt(np.mean((errors-errors.mean(-1,keepdims=True))**2,axis=-1))
    miss=np.sqrt(np.mean(errors**2,axis=-1))
    diff=np.max(abs(np.diff(errors,axis=-1)),axis=-1)
    return dict(shape=float(np.quantile(shape,.75)),miss=float(np.quantile(miss,.75)),event=float(np.quantile(diff,.95)))

def evaluate(pred,truth,mu,geometry,thresholds):
    e=pred-truth;innovation=truth-mu;shape=innovation-innovation.mean(-1,keepdims=True)
    shapep=(pred-mu)-(pred-mu).mean(-1,keepdims=True)
    P,_,_,rank=projection(geometry)
    trueevent=np.max(abs(np.diff(innovation,axis=-1)),axis=-1)>thresholds['event']
    predevent=np.max(abs(np.diff(pred-mu,axis=-1)),axis=-1)>thresholds['event']
    tp=np.sum(trueevent&predevent);fp=np.sum(~trueevent&predevent);fn=np.sum(trueevent&~predevent)
    return dict(nrmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
        shape_nrmse=float(np.sqrt(np.mean((shapep-shape)**2))),observed_innovation_nrmse=float(np.sqrt(np.mean((e@P)**2))),
        complementary_added_direction_nrmse=float(np.sqrt(np.mean((e@PEXTRA)**2))),projection_rank=rank,
        high_shape_fraction=float(np.mean(np.sqrt(np.mean(shape**2,axis=-1))>thresholds['shape'])),
        forecast_miss_fraction=float(np.mean(np.sqrt(np.mean(innovation**2,axis=-1))>thresholds['miss'])),
        event_tp=int(tp),event_fp=int(fp),event_fn=int(fn),event_tn=int(np.sum(~trueevent&~predevent)),
        event_f1=float(2*tp/max(2*tp+fp+fn,1)))

def perturb(truth,mu,errors,kind):
    """Changes only protected simulator target; original public context fixed."""
    th=public_thresholds(errors);A=max(2*th['miss'],.1);x=GRID
    if kind=='missing_peak':
        addition=A*np.exp(-.5*((x-4/7)/(.8/7))**2)
        target=truth+addition[None,None,:]
    elif kind=='time_warp':
        # Shift reference field by two nodes, constant boundary extension.
        target=np.stack([np.interp(np.clip(x-2/7,0,1),x,row) for row in truth.reshape(-1,8)]).reshape(truth.shape)
    elif kind=='change_point':
        target=truth+A*(x>=4/7)[None,None,:]
    else:raise ValueError(kind)
    return target,dict(kind=kind,amplitude=A,public_thresholds=th,shift_nodes=2 if kind=='time_warp' else 0,position_node=4)

def source_lock():
    files=[Path(__file__),HERE/'preregistration.md',ROUND/'frozen_model.json',ROUND/'test_split_lock.json']
    files+=list(ROUND.glob('*.py'))+list(UPGRADE.glob('*.py'))+list((UPGRADE/'vendor').rglob('*.py'))
    files+=list((SNAP/'work/proposal/data').glob('*_canonical.npz'))
    files+=list((UPGRADE/'results').glob('confirmatory_v4_*/prior_*.pt'))
    files+=list((UPGRADE/'results').glob('confirmatory_v4_*/prior_*.json'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}

def preflight():
    rows=[]
    for scene in ['beijing','metro','occupancy']:
        p,cached,_=primary(scene,101,0,0);truth=p.pop('truth');d=scene_data(scene);world=WORLDS[0]
        rec=draw_records(truth,p['mu'],d,world,101)
        context={k:p[k] for k in ['mu','pvar','errors']}
        for geo in ['comp','single','direct']:
            pack,offline=generalized_encode(rec,p['mu'],d,p['R'],world,int(p['codec_seed']),geo,'mixed')
            ref=encode(rec,p['mu'],d,p['R'],world,int(p['codec_seed']),geo=='comp')[:5] if geo!='direct' else fine_channel.encode(rec,p['mu'],d,p['R'],world,int(p['codec_seed']))
            for key,value in zip(['counts','rad','centers','ng','views'],ref):assert np.array_equal(pack[key],value),(scene,geo,key)
        pack,offline=generalized_encode(rec,p['mu'],d,p['R'],world,int(p['codec_seed']),'comp','mixed')
        st=time.perf_counter();pred,diag=fit_packet(scene,pack,context,world,101)
        pred=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);gap=float(np.max(abs(pred-cached)));assert gap<1e-10
        nominalseconds=time.perf_counter()-st
        st=time.perf_counter();rp,rd=fit_packet(scene,pack,context,world,101,rankone=True);assert rp.shape==truth.shape and np.isfinite(rp).all()
        rseconds=time.perf_counter()-st
        st=time.perf_counter();op,od=fit_packet(scene,pack,context,world,101,oracle=offline['clock_expected_all']);assert op.shape==truth.shape and np.isfinite(op).all()
        oseconds=time.perf_counter()-st
        row=dict(scene=scene,primary_max_abs_gap=gap,all_mixed_encoders_exact=True,nominal_seconds=nominalseconds,rankone_seconds=rseconds,oracle_seconds=oseconds)
        rows.append(row);print('PREFLIGHT',json.dumps(row),flush=True)
    jsonsave(HERE/'preflight.json',rows)

def run(study,chunk,chunks):
    assert (HERE/'lock.json').exists(),'Freeze preregistration/source before running.'
    locked=json.loads((HERE/'lock.json').read_text());assert source_lock()==locked['source_hashes'],'Frozen source changed.'
    if study=='c1':jobs=[(scene,s,b,w,'nominal') for scene in ['beijing','metro','occupancy'] for s in SEEDS for b in range(20) for w in WORLD_IDS]
    else:jobs=[(scene,s,b,w,kind) for scene in ['beijing','metro','occupancy'] for s in C2SEEDS for b in range(20) for w in [0,3] for kind in ['missing_peak','time_warp','change_point']]
    jobs=jobs[chunk::chunks];out=HERE/'results'/study;out.mkdir(parents=True,exist_ok=True);rows=[];windowrows=[];begin=time.perf_counter()
    done=0;datas={}
    for scene,s,b,w,kind in jobs:
        case=f'{scene}_{s}_{b}_{w}'+('' if study=='c1' else '_'+kind)
        final=out/'cases'/f'{case}.npz';metricfile=out/'case_metrics'/f'{case}.csv'
        if final.exists() and metricfile.exists():
            with metricfile.open(newline='',encoding='utf-8') as f:rows.extend(list(csv.DictReader(f)))
            done+=1;continue
        p,cached,sourcepath=primary(scene,s,b,w);truth=p.pop('truth');world=WORLDS[w]
        if scene not in datas:datas[scene]=scene_data(scene)
        d=datas[scene];mu=p['mu'];context={k:p[k] for k in ['mu','pvar','errors']};th=public_thresholds(p['errors'])
        if study=='c2':truth,intervention=perturb(truth,mu,p['errors'],kind);truth=np.clip(truth,d['lo'][:,None,None],d['hi'][:,None,None])
        else:intervention=dict(kind='nominal')
        rec=draw_records(truth,mu,d,world,s+b*23+w*101)
        archive=dict(truth=truth,mu=mu,public_errors=p['errors'],R=p['R'],pvar=p['pvar'],
            rho_i=rec['rho_i'],clock_a=rec['a'],bad=rec['bad'],std=d['std'],public_thresholds=np.array(list(th.values())))
        localrows=[];diagnostics={};packs={};offlines={};predictions={}
        specs=[('comp','mixed'),('single','mixed'),('direct','mixed'),('comp','residual'),('single','residual'),('direct','residual')] if study=='c1' else [('comp','mixed'),('single','mixed')]
        for geo,branch in specs:
            arm=geo+'_'+branch;pack,offline=generalized_encode(rec,mu,d,p['R'],world,int(p['codec_seed']),geo,branch)
            if study=='c1' and arm=='comp_mixed':
                assert np.array_equal(pack['counts'],p['counts']);assert np.array_equal(pack['rad'],p['rad']);assert np.array_equal(pack['centers'],p['centers'])
                pred=cached;diag=dict(exact_primary_cache=True,source_sha256=sha(sourcepath.with_name(sourcepath.name.replace('packet_','predictions_'))));seconds=0.
            else:
                st=time.perf_counter();pred,diag=fit_packet(scene,pack,context,world,s);seconds=time.perf_counter()-st
            predictions[arm]=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);diagnostics[arm]=diag;packs[arm]=pack;offlines[arm]=offline
            for key,value in pack.items():archive[f'{arm}__{key}']=np.asarray(value)
            for key,value in offline.items():archive[f'{arm}__offline__{key}']=np.asarray(value)
            ce=(fine_channel.clock_estimate if geo=='direct' else clock_estimate)(pack['counts'],world['eps'],list(pack['views']))
            archive[f'{arm}__clock_estimated']=ce
            hm=offline['clock_expected_all']
            diagnostics[arm]['offline_clock_l1']=float(np.mean(np.sum(abs(ce-hm),axis=-1)))
            diagnostics[arm]['offline_clock_rho_rmse']=float(np.sqrt(np.mean((ce[...,1:].sum(-1)-hm[...,1:].sum(-1))**2)))
            diagnostics[arm]['seconds']=seconds
        pack=packs['comp_mixed'];offline=offlines['comp_mixed']
        st=time.perf_counter();pred,diag=fit_packet(scene,pack,context,world,s,rankone=True)
        predictions['comp_mixed_rankone']=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);diagnostics['comp_mixed_rankone']={**diag,'seconds':time.perf_counter()-st,'diagnostic_simplified_control':True}
        if study=='c1' and w!=5:
            st=time.perf_counter();pred,diag=fit_packet(scene,pack,context,world,s,oracle=offline['clock_expected_all'])
            predictions['comp_mixed_clockoracle']=np.clip(pred,d['lo'][:,None,None],d['hi'][:,None,None]);diagnostics['comp_mixed_clockoracle']={**diag,'seconds':time.perf_counter()-st,'offline_evaluation_only':True,'oracle_definition':'expected registered assigned cohort rho_i*a, no target field labels'}
        predictions['public_forecast']=mu.copy();diagnostics['public_forecast']=dict(seconds=0.,reference_only=True)
        for arm,pred in predictions.items():
            assert pred.shape==truth.shape and np.isfinite(pred).all()
            archive['prediction__'+arm]=pred;geo=arm.split('_')[0] if arm.startswith(('comp','single','direct')) else 'comp'
            row=dict(study=study,scene=scene,seed=s,block=b,world=w,perturbation=kind,method=arm,N=world['N'],eps=world['eps'],rho=world['rho'],alpha=world['alpha'],
                seconds=diagnostics[arm]['seconds'],**evaluate(pred,truth,mu,geo,th))
            localrows.append(row)
            e=pred-truth;innov=truth-mu
            for c in range(truth.shape[0]):
                for t in range(truth.shape[1]):
                    windowrows.append(dict(study=study,scene=scene,seed=s,block=b,world=w,perturbation=kind,method=arm,site=c,horizon=t,
                        squared_error=float(np.mean(e[c,t]**2)),absolute_error=float(np.mean(abs(e[c,t]))),
                        high_shape=int(np.sqrt(np.mean((innov[c,t]-innov[c,t].mean())**2))>th['shape']),
                        forecast_miss=int(np.sqrt(np.mean(innov[c,t]**2))>th['miss'])))
        final.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(final,**archive)
        jsonsave(out/'diagnostics'/f'{case}.json',dict(case=case,primary_packet=str(sourcepath.relative_to(ROOT)),primary_packet_sha256=sha(sourcepath),
            intervention=intervention,thresholds=th,estimator_excludes_truth=True,estimated_clock_only_for_main=True,diagnostics=diagnostics))
        writecsv(metricfile,localrows);rows.extend(localrows);done+=1
        writecsv(out/f'metrics_{chunk}.csv',rows);writecsv(out/f'window_metrics_{chunk}.csv',windowrows)
        jsonsave(out/f'progress_{chunk}.json',dict(completed_cases=done,expected_cases=len(jobs),wall_seconds=time.perf_counter()-begin,last_case=case))
        print(study.upper(),case,'complete',done,'/',len(jobs),'elapsed',round(time.perf_counter()-begin,1),flush=True)
    stable=source_lock()==locked['source_hashes']
    jsonsave(out/f'run_{chunk}.json',dict(completed_cases=done,expected_cases=len(jobs),complete=done==len(jobs),source_unchanged=stable,wall_seconds=time.perf_counter()-begin))
    assert stable

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--freeze',action='store_true')
    ap.add_argument('--study',choices=['c1','c2']);ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=1)
    a=ap.parse_args()
    if a.preflight:preflight()
    elif a.freeze:
        assert (HERE/'preflight.json').exists();assert not (HERE/'lock.json').exists()
        jsonsave(HERE/'lock.json',dict(frozen_unix=time.time(),source_hashes=source_lock(),seeds=SEEDS,c2seeds=C2SEEDS,c1_worlds=WORLD_IDS,projection_ranks=dict(comp=RCOMP,single=RSINGLE),preregistration=sha(HERE/'preregistration.md')))
    else:run(a.study,a.chunk,a.chunks)
