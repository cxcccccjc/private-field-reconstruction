"""Final-rule completion. Preserve the legacy common module's import identity."""
from pathlib import Path
import os,sys,json,time,hashlib,importlib.util,contextlib,copy
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(ROOT/'work/solver_completion_20261015'))
import runtime as rt
np,pd,torch,r,c,u,q,p,m,o=rt.np,rt.pd,rt.torch,rt.r,rt.c,rt.u,rt.q,rt.p,rt.m,rt.o
torch.set_num_threads(1)
OUT=ROOT/'outputs/comprehensive_completion_20261016'
PREV=rt.OUT;HOUR=ROOT/'outputs/confirmation_hour1_20261015';FOLLOW=ROOT/'outputs/fusion_followup_20261015'
read,packet,sha,stamp,metrics=rt.read,rt.packet,rt.sha,rt.stamp,rt.metrics

def module(name,path):
    sp=importlib.util.spec_from_file_location(name,path);z=importlib.util.module_from_spec(sp)
    sys.modules[name]=z;sp.loader.exec_module(z);return z
sv=module('final_frozen_solver',ROOT/'work/solver_completion_20261015/solver.py')
gate=module('final_public_gate',ROOT/'work/solver_completion_20261015/guard.py').mask

def save(path,value):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=p.json_default),encoding='utf8');os.replace(tmp,path)

def arrays(path,**value):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve());path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**value)

def complete_input(sc,pk):
    pk=dict(pk)
    if 'lo' not in pk:pk.update(r.bounds(sc))
    return rt.clean_input(pk)

@contextlib.contextmanager
def alteration(pk,uniform=False):
    # Exact clipped integration must follow the actual cohort views.
    original_mask=rt.core.e.MASK
    rt.core.e.MASK=original_mask[np.asarray(pk['views'],int)].copy()
    originals=[]
    if uniform:
        for mod in {m,sys.modules.get('model_upgrade')} - {None}:
            old=mod.clock_estimate
            def fn(counts,eps,views,old=old):
                z=old(counts,eps,views);z[...,1:]=z[...,1:].sum(-1,keepdims=True)/4;return z
            originals.append((mod,old));mod.clock_estimate=fn
    try:yield
    finally:
        rt.core.e.MASK=original_mask
        for mod,old in originals:mod.clock_estimate=old

def solve(sc,pk,eps,rule,base,controls=False,uniform=False):
    z=complete_input(sc,pk);diags={};cache={}
    with alteration(z,uniform):
        def get(name,cf):
            ck=name+':'+cf['id']
            if ck not in cache:cache[ck],diags[ck]=sv.fit(sc,z,eps,name,cf)
            return cache[ck]
        pp=rule['primary'];aux=get(pp['partner'],pp['config'])
        preds={'Base':rt.bounded(base,z),'Auxiliary':aux,'our':rt.mix(base,aux,pp['weight'],z)}
        if controls:
            preds['GLS']=get('GLS',rule['GLS']['config'])
            pred,diag=c.scalar(z,eps,rule['Scalar-D10']['config'],'Scalar-D10')
            preds['Scalar-D10']=rt.bounded(pred,z);diags['Scalar-D10']=diag
    assert all(np.isfinite(v).all() for v in preds.values())
    return preds,diags

def rules():
    z=copy.deepcopy(read(PREV/'policies.json')['policies']['original'])
    extra=OUT/'public_policies.json'
    if extra.exists():
        for sc,epss in read(extra)['policies'].items():z[sc].update(epss)
    return z

def persist_field(dd,start,shape):
    return np.broadcast_to(dd['y'][int(start)-1,:,-1][:,None,None],shape).copy()

def fingerprint(pth):return {str(x.relative_to(pth)):sha(x) for x in pth.rglob('*') if x.is_file() and x.suffix in {'.tex','.pdf','.bib','.cls'}}
