"""Publicly select simple residual estimators, then evaluate frozen test cases.

The existing method, source models, and main results remain read-only.
"""
from pathlib import Path
import sys,os,json,importlib.util,argparse,time,hashlib,types
ROOT=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location('objective_control_helpers',Path(__file__).with_name('run_default_objectives.py'))
o=importlib.util.module_from_spec(sp);sys.modules[sp.name]=o;sp.loader.exec_module(o)
s=o.s;p=s.pr;np=o.np;torch=o.torch;m=o.m
torch.set_num_threads(1)
from validate_models import public_assets
OUT=ROOT/'outputs/residual_minimal_controls_20261013'
PUBLIC=ROOT/'outputs/residual_author_public_selection_20261013'
SCENES=['beijing','metro','occupancy'];METHODS=['Scalar-D10','Scalar-D4','GLS']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(x,indent=2,default=p.json_default),encoding='utf-8')
def candidates(scene,method):
    if method.startswith('Scalar'):
        return [dict(id=f'{base}_{scale}',base=base,scale=scale) for base in ['zero','public_bias'] for scale in [0.,.25,1.,4.,16.]]
    if scene=='metro':
        return [dict(id=f'cov_{scale}',kind='covariance',scale=scale) for scale in [.25,1.,2.,4.]]
    return [dict(id=f'{base}_r{rank}_s{scale}',kind='nodal',base=base,rank=rank,scale=scale)
            for base in ['innovation','level'] for rank in [1,2,4,7] for scale in [.25,1.,4.]]
def sources():
    return {str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in
            [Path(__file__),Path(o.__file__),Path(m.__file__),p.C1_SOURCE]}
def register():
    pc=read(PUBLIC/'contract.json');jobs=[]
    for case in pc['public_cases']:
        for method in METHODS:
            for cfg in candidates(case[0],method):jobs.append(dict(case=case,method=method,choice=cfg))
    contract=dict(public_cases=pc['public_cases'],jobs=jobs,source_hashes=sources(),
      selection='mean NRMSE over 8 public blocks x 2 public report/predictor repetitions per scene/epsilon/method; no test labels',
      test_cases=240,test_author_cases='same 20 blocks x 2 repetitions x 2 budgets x 3 scenes',
      scalar='One forecast-level correction per site/window. Exact convex scalar category loss with public quadratic penalty, solved by 80 derivative bisections on [-R,R]. Public bias is mean truth-minus-forecast calibration error.',
      d10='Same retained G2/D10 counts and 75-step estimated clock; temporal field correction restricted to a constant.',
      d4='One all-population active/null sign report with D=4. Same acquired events and event budget in an exclusive alternative execution. No fine-time category; clock is reduced to aggregate activity. One scalar correction.',
      gls='Full signed covariance at public initialization and inferred clock, exact clipped expectation. Nodal rank/base/strength or traffic covariance strength selected on public packets independently of NLL selections. 160 original Adam steps.',
      all_original_rows_unchanged=True)
    path=OUT/'contract.json'
    if path.exists():assert read(path)==contract
    else:save(path,contract)
    print('REGISTERED',len(jobs),'public candidate fits',flush=True)

def encode4(rec,mu,R,eps,coins):
    C,T,N=rec['A'].shape;result=np.empty((C,T,4),dtype=np.int64)
    rng=np.random.default_rng(coins+417);lam=(np.exp(eps)-1)/(np.exp(eps)+3)
    for c,t in np.ndindex(C,T):
        active=rec['A'][c,t];u=rec['u'][c,t]
        center=np.interp(u,m.GRID,mu[c,t]);rr=np.where(active,np.clip((rec['y'][c,t]-center)/R[c,t],-1,1),0.)
        latent=2*(~active).astype(int)+(rng.random(N)>=(1+rr)/2).astype(int)
        z=np.where(rng.random(N)<lam,latent,rng.integers(0,4,N))
        result[c,t]=np.bincount(z,minlength=4)
    assert np.all(result.sum(-1)==N)
    return result

def scalar(packet,eps,choice,kind):
    mu=packet['mu'];R=packet['rad'][:,:,0];N=int(packet['ng'].sum())
    var=np.broadcast_to(packet['pvar'],R.shape)
    prior=np.zeros_like(R) if choice['base']=='zero' else packet['errors'].mean(axis=(0,3))
    prior=np.clip(prior,-R,R)
    if kind=='Scalar-D4':
        counts=packet['counts4'][:,:,None,:];q=1/(np.exp(eps)+3);lam=1-4*q
        rho=np.clip((counts[...,:2].sum(-1)/N-2*q)/lam,0,1)
        a=np.stack([q+lam*rho/2,q+lam*rho/2,q+lam*(1-rho)/2,q+lam*(1-rho)/2],axis=-1)
        bb=np.stack([lam*rho/2,-lam*rho/2,np.zeros_like(rho),np.zeros_like(rho)],axis=-1)/R[:,:,None,None]
    else:
        counts=packet['counts'];q=1/(np.exp(eps)+9);lam=1-10*q
        clock=m.clock_estimate(counts,eps,list(packet['views']))
        a=[];bb=[]
        for g,v in enumerate(packet['views']):
            mat=m.clock_matrix(eps,int(v));pair=clock[:,:,g]@mat.T
            mass=(pair[...,:4]-2*q)/lam;rho=clock[:,:,g,1:].sum(-1)
            ag=[];bg=[]
            for k in range(4):
                ag.extend([q+lam*mass[...,k]/2]*2)
                bg.extend([lam*mass[...,k]/(2*R),-lam*mass[...,k]/(2*R)])
            ag.extend([q+lam*(1-rho)/2]*2);bg.extend([np.zeros_like(R)]*2)
            a.append(np.stack(ag,-1));bb.append(np.stack(bg,-1))
        a=np.stack(a,2);bb=np.stack(bb,2)
    freq=counts/N
    def derivative(delta):
        law=a+bb*delta[:,:,None,None]
        return -(freq*bb/np.maximum(law,1e-15)).sum((-1,-2))+choice['scale']*(delta-prior)/(N*var)
    low=-R.copy();high=R.copy()
    for _ in range(80):
        mid=(low+high)/2;positive=derivative(mid)>0
        high=np.where(positive,mid,high);low=np.where(positive,low,mid)
    delta=(low+high)/2
    return mu+delta[...,None],dict(max_interior_gradient=float(np.max(abs(derivative(delta))*((abs(delta)<R-1e-9)))),constant_correction=True)

def gls(scene,packet,eps,choice):
    los,state=o.objective('gls160')
    if choice['kind']=='covariance':
        cfg=p.MODEL[scene]['config'];mean,cov=o.covariance_calibration(packet['errors'],cfg['kind'],cfg['shrink'],cfg['bias'])
        env=dict(o.map_fit.__globals__);env['channel_loss']=los;fn=o.clone(o.map_fit,env)
        pred,diag=fn(packet['counts'],packet['mu'],packet['rad'],packet['centers'],packet['ng'],eps,list(packet['views']),mean,cov,0.,choice['scale'],steps=160,
                    bounds=(np.array(p.MODEL[scene]['physical_lo']),np.array(p.MODEL[scene]['physical_hi'])),covariance_kind=cfg['kind'],clock_cut=True)
    else:
        env=dict(m.fit.__globals__);env['channel_loss']=los;fn=o.clone(m.fit,env)
        base=packet['mu'] if choice['base']=='innovation' else np.zeros_like(packet['mu'])
        var=packet['pvar'] if choice['base']=='innovation' else np.ones_like(packet['pvar'])
        pred,diag=fn(packet['counts'],base,packet['rad'],packet['centers'],packet['ng'],var,eps,list(packet['views']),choice['rank'],0.,steps=160,
                    reg=choice['scale']/(2*sum(packet['ng'])),clock_cut=True)
    return pred,dict(min_variance_eigenvalue=state['mineig'],steps=160)

def packet_input(z):return {k:z[k] for k in ['counts','mu','rad','centers','ng','views','pvar','errors','counts4']}
def fitting(scene,z,eps,method,choice):
    inp=packet_input(z);start=time.perf_counter()
    pred,diag=scalar(inp,eps,choice,method) if method.startswith('Scalar') else gls(scene,inp,eps,choice)
    pred=np.clip(pred,z['lo'][:,None,None],z['hi'][:,None,None]);error=pred-z['truth']
    return pred,dict(rmse=float(np.sqrt((error*error).mean())),mae=float(abs(error).mean()),seconds=time.perf_counter()-start),diag

def prepare_packets():
    contract=read(OUT/'contract.json');ds={};assets={}
    for phase in ['public','test']:
        if phase=='public':cases=contract['public_cases'];index=None
        else:
            cases=[(sc,z,b,w) for sc in SCENES for z in [101,211] for b in range(20) for w in [0,3]]
            _,index=s.primary_maps()
        for scene,seed,block,wi in cases:
            label=f'{scene}_{seed}_{block}_{wi}';dest=OUT/f'{phase}_packets'/f'{label}.npz'
            if dest.exists():continue
            if scene not in ds:ds[scene]=p.scene_data(scene)
            d=ds[scene]
            z=s.load_npz(PUBLIC/'public_packets'/f'{label}.npz') if phase=='public' else s.load_npz(index[label])
            if 'pvar' not in z:
                if (scene,seed) not in assets:assets[scene,seed]=public_assets(scene,seed,d)
                z['pvar']=assets[scene,seed][2]
            z['lo']=d['lo'];z['hi']=d['hi'];R=z['rad'][:,:,0];world=p.WORLDS[wi]
            rec=p.draw_records(z['truth'],z['mu'],d,world,seed+block*23+wi*101)
            check,_=p.GENERALIZED_ENCODE(rec,z['mu'],d,R,world,seed+block*41+wi*301,'comp','residual')
            assert np.array_equal(check['counts'],z['counts'])
            z['counts4']=encode4(rec,z['mu'],R,world['eps'],seed+block*41+wi*301)
            if phase=='test':
                cache=s.load_npz(index[label].with_name('predictions_'+label+'.npz'));z['our']=cache['our_residual_primary']
            dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**z)
    save(OUT/'packets_complete.json',dict(public_cases=96,test_cases=240,same_event_D10_reencoding_exact=True))
    print('PACKETS READY',flush=True)

def run_public(chunk,chunks):
    contract=read(OUT/'contract.json');assert sources()==contract['source_hashes']
    for j,job in list(enumerate(contract['jobs']))[chunk::chunks]:
        dest=OUT/'public_results'/f'{j:05d}.json'
        if dest.exists():continue
        scene,seed,block,wi=job['case'];label='_'.join(map(str,job['case']));z=s.load_npz(OUT/'public_packets'/f'{label}.npz')
        pred,metrics,diag=fitting(scene,z,p.WORLDS[wi]['eps'],job['method'],job['choice'])
        save(dest,dict(index=j,case=job['case'],method=job['method'],choice=job['choice'],metrics=metrics,diagnostic=diag))
        np.savez_compressed(dest.with_suffix('.npz'),prediction=pred)
        print('PUBLIC',j,label,job['method'],metrics['rmse'],flush=True)
    save(OUT/f'public_worker_{chunk}.json',dict(complete=True))

def select():
    import pandas as pd
    contract=read(OUT/'contract.json');files=sorted((OUT/'public_results').glob('*.json'));assert len(files)==len(contract['jobs'])
    rows=[]
    for path in files:
        z=read(path);sc,se,b,w=z['case'];rows.append(dict(scene=sc,seed=se,block=b,world=w,eps=p.WORLDS[w]['eps'],method=z['method'],candidate=z['choice']['id'],**z['metrics']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'public_metrics.csv',index=False)
    scores=df.groupby(['scene','eps','method','candidate']).agg(rmse=('rmse','mean'),n=('rmse','size')).reset_index();assert (scores.n==16).all()
    chosen={}
    for (sc,eps,meth),sub in scores.groupby(['scene','eps','method']):
        win=sub.sort_values(['rmse','candidate']).iloc[0];choice=next(c for c in candidates(sc,meth) if c['id']==win.candidate)
        chosen.setdefault(sc,{}).setdefault(str(eps),{})[meth]=choice
    save(OUT/'chosen.json',dict(public_only=True,policies=chosen));scores.to_csv(OUT/'public_scores.csv',index=False)
    print(json.dumps(chosen,indent=2),flush=True)

def run_test(chunk,chunks):
    contract=read(OUT/'contract.json');assert sources()==contract['source_hashes'];policies=read(OUT/'chosen.json')['policies']
    jobs=[(sc,se,b,w,meth) for sc in SCENES for se in [101,211] for b in range(20) for w in [0,3] for meth in METHODS]
    for scene,seed,block,wi,method in jobs[chunk::chunks]:
        label=f'{scene}_{seed}_{block}_{wi}';dest=OUT/'test_results'/f'{label}_{method}.json'
        if dest.exists():continue
        z=s.load_npz(OUT/'test_packets'/f'{label}.npz');eps=p.WORLDS[wi]['eps'];choice=policies[scene][str(eps)][method]
        pred,metrics,diag=fitting(scene,z,eps,method,choice)
        save(dest,dict(case=[scene,seed,block,wi],method=method,choice=choice,metrics=metrics,diagnostic=diag))
        np.savez_compressed(dest.with_suffix('.npz'),prediction=pred)
        print('TEST',label,method,metrics['rmse'],flush=True)
    save(OUT/f'test_worker_{chunk}.json',dict(complete=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['register','prepare','public','select','test']);ap.add_argument('--chunk',type=int,default=0);ap.add_argument('--chunks',type=int,default=9);args=ap.parse_args()
    if args.mode=='register':register()
    elif args.mode=='prepare':prepare_packets()
    elif args.mode=='public':run_public(args.chunk,args.chunks)
    elif args.mode=='select':select()
    else:run_test(args.chunk,args.chunks)
