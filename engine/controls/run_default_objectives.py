"""Default-packet objective/clock/budget controls, preserving selected bases/ranks."""
from pathlib import Path
import os,sys,importlib.util,json,inspect,types,argparse,time,hashlib
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('obj_helpers',ROOT/'work/residual_supplement_20261013/run_residual_supplement.py')
s=importlib.util.module_from_spec(spec);sys.modules[spec.name]=s;spec.loader.exec_module(s)
np=s.np;torch=s.torch;torch.set_num_threads(1)
import mechanism as m
from model_upgrade import map_fit,covariance_calibration
OUT=ROOT/'outputs/residual_default_objectives_20261013';OUT.mkdir(exist_ok=True)
BLOCKS=[2,6,10,14,18];SEEDS=[101,211];WORLDS=[0,3]
METHODS=['nll160','gls160','diag160','joint_clock160','uniform_clock160','nll320']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,default=s.pr.json_default),encoding='utf-8')
def register():
    lock=dict(scenes=['beijing','metro','occupancy'],blocks=BLOCKS,repetitions=SEEDS,worlds=WORLDS,methods=METHODS,cases=60,fits=360,
      packet='canonical G2/D10 pure residual counts; no new event generation',selection='freeze per-window rank and base chosen by the primary NLL decoder, identical for all replacements; conditional decoder control, not independent method selection',
      covariance='GLS per-report covariance diag(pair probabilities)-signed mean outer product, fixed at common public initialization and estimated clock; matched data/prior scaling',
      clock='75-update original initializer; uniform control retains estimated activity mass, divides equally across four Bernstein components; joint control initializes from original estimate',
      budget='160 original updates and 320 sensitivity; original final iterate for nodal fits, best recorded iterate for traffic; no test tuning',
      excludes=['raw individual support','test truth from estimator'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==lock
    else:save(p,lock)
    return lock
def clone(fn,env):return types.FunctionType(fn.__code__,env,fn.__name__,fn.__defaults__,fn.__closure__)
def traced_nodal(env):
    src=inspect.getsource(m.fit)
    src=src.replace(' for _ in range(steps):',' history=[];gradients=[]\n for _ in range(steps):')
    src=src.replace('  opt.zero_grad();loss.backward();opt.step()','  history.append(float(loss.detach()))\n  opt.zero_grad();loss.backward();gradients.append(float(coeff.grad.norm()));opt.step()')
    src=src.replace("weights=torch.softmax(logits,dim=-1).detach().numpy()[...,1:])","weights=torch.softmax(logits,dim=-1).detach().numpy()[...,1:],history=history,gradient_norms=gradients)")
    exec(compile(src,'default_nodal_instrumentation','exec'),env)
    return env['fit']
def objective(kind):
    state={}
    def loss(p,counts,ng,alpha,profile):
        if kind not in ['gls160','diag160']:return m.channel_loss(p,counts,ng,alpha,profile)
        assert alpha==0
        if not state:
            p0=p.detach();pairs=p0[...,:8].reshape(*p0.shape[:-1],4,2)
            ss=pairs.sum(-1);dd=pairs[...,0]-pairs[...,1]
            vv=torch.diag_embed(ss)-dd[...,None]*dd[...,None,:]
            state['P']=torch.linalg.inv(vv);state['D']=1/torch.diagonal(vv,dim1=-2,dim2=-1)
            state['mineig']=float(torch.linalg.eigvalsh(vv).min())
            freq=counts/ng[None,None,:,None]
            state['emp']=torch.tensor(freq[...,0:8:2]-freq[...,1:8:2],dtype=p.dtype)
            state['frac']=torch.tensor(ng/ng.sum(),dtype=p.dtype)
        z=p[...,0:8:2]-p[...,1:8:2]-state['emp']
        energy=torch.einsum('ctgk,ctgkl,ctgl->ctg',z,state['P'],z) if kind=='gls160' else (z*z*state['D']).sum(-1)
        return .5*(energy*state['frac']).sum(-1).mean()
    return loss,state
def decode(scene,p,selection,eps,kind):
    mu=p['mu'];C,T,Q=mu.shape;steps=320 if kind=='nll320' else 160
    ck=m.clock_estimate(p['counts'],eps,list(p['views']))
    if kind=='uniform_clock160':ck[...,1:]=ck[...,1:].sum(-1,keepdims=True)/4
    fixed=lambda *args:ck.copy()
    traces=[];start=time.perf_counter()
    if scene=='metro':
        cfg=s.pr.MODEL[scene]['config'];mean,cov=covariance_calibration(p['errors'],cfg['kind'],cfg['shrink'],cfg['bias'])
        los,st=objective(kind);env=dict(map_fit.__globals__);env.update(channel_loss=los,clock_estimate=fixed)
        fn=clone(map_fit,env)
        pred,diag=fn(p['counts'],mu,p['rad'],p['centers'],p['ng'],eps,list(p['views']),mean,cov,0.,cfg['scale'],steps=steps,
            bounds=(np.array(s.pr.MODEL[scene]['physical_lo']),np.array(s.pr.MODEL[scene]['physical_hi'])),covariance_kind=cfg['kind'],clock_cut=kind!='joint_clock160')
        traces.append(dict(history=diag['history'],min_variance_eigenvalue=st.get('mineig'),coordinates=8))
    else:
        ranks=np.array(selection['selected_rank']);bases=np.array(selection['selected_base']);pred=np.empty_like(mu)
        for basekind in ['innovation','level']:
            for rank in [1,2,4,7]:
                mask=(ranks==rank)&(bases==basekind)
                if not mask.any():continue
                base=mu if basekind=='innovation' else np.zeros_like(mu);var=p['pvar'] if basekind=='innovation' else np.ones_like(p['pvar'])
                los,st=objective(kind);env=dict(m.fit.__globals__);env.update(channel_loss=los,clock_estimate=fixed)
                fn=traced_nodal(env)
                f,diag=fn(p['counts'],base,p['rad'],p['centers'],p['ng'],var,eps,list(p['views']),rank,0.,steps=steps,clock_cut=kind!='joint_clock160')
                pred[mask]=f[mask]
                traces.append(dict(rank=rank,base=basekind,windows=int(mask.sum()),history=diag['history'],gradient_norms=diag['gradient_norms'],min_variance_eigenvalue=st.get('mineig')))
    lo=np.array(s.pr.MODEL[scene]['physical_lo'])[:,None,None];hi=np.array(s.pr.MODEL[scene]['physical_hi'])[:,None,None]
    return np.clip(pred,lo,hi),traces,time.perf_counter()-start
def run(scene,pilot=False):
    register();_,pm=s.primary_maps();dataset=s.pr.scene_data(scene)
    jobs=[(seed,b,w) for seed in SEEDS for b in BLOCKS for w in WORLDS]
    if pilot:jobs=jobs[:1]
    for seed,b,w in jobs:
        label=f'{scene}_{seed}_{b}_{w}';pfile=pm[label];dest=OUT/'cases'/f'{label}.json'
        if dest.exists():continue
        raw=s.load_npz(pfile);cached=s.load_npz(pfile.with_name('predictions_'+label+'.npz'))
        selection=read(pfile.with_name('diagnostic_'+label+'.json'))['fit_diagnostic']
        inp={k:raw[k] for k in ['counts','mu','rad','centers','ng','views','pvar','errors']};eps=4. if w==0 else 1.
        fields={};rows=[];logs={}
        for kind in METHODS:
            f,diag,seconds=decode(scene,inp,selection,eps,kind)
            if kind=='nll160':assert np.max(abs(f-cached['our_residual_primary']))<1e-8,(label,np.max(abs(f-cached['our_residual_primary'])))
            assert np.isfinite(f).all()
            e=f-cached['truth'];fields[kind]=f;logs[kind]=diag
            rows.append(dict(scene=scene,seed=seed,block=b,world=w,eps=eps,method=kind,rmse=float(np.sqrt((e*e).mean())),mae=float(abs(e).mean()),seconds=seconds))
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest.with_suffix('.npz'),truth=cached['truth'],**fields)
        save(dest,dict(case=label,rows=rows,diagnostics=logs,nll_reproduces_primary=True,selection=selection,source_packet=str(pfile.relative_to(ROOT))))
        print('DONE',label,{z['method']:round(z['rmse'],5) for z in rows},flush=True)
    save(OUT/f'completion_{scene}{"_pilot" if pilot else ""}.json',dict(complete=True,cases=len(jobs)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scene',choices=['beijing','metro','occupancy']);ap.add_argument('--pilot',action='store_true');ap.add_argument('--register',action='store_true');a=ap.parse_args()
    if a.register:register()
    if a.scene:run(a.scene,a.pilot)
