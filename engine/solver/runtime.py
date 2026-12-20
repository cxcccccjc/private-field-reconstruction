"""Read-only adapters to frozen research artifacts; new outputs are isolated."""
from pathlib import Path
import sys, json, os, time, hashlib, copy, importlib.util
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(ROOT/'work/constraint_repair_20261015'))
import core
from regression import public_inputs, jobs as original_jobs
s=core.s
np,pd,torch,r,c,u,q,p,m,o=s.np,s.pd,s.torch,s.r,s.c,s.u,s.q,s.p,s.m,s.o
OUT=ROOT/'outputs/solver_completion_20261015'
ANCHOR=core.OUT/'anchor_revision'
PAPER=ROOT/'outputs/manuscript_versions/002_style_aligned'
READERS={'external':core.OLD/'external','fresh':core.OUT/'fresh/external'}
PARTNERS=['GLS','Scalar-D10',r.t.METHOD,'previous_GLS','previous_NLL','candidate','candidate_NLL']
read=s.read;packet=s.packet;sha=s.sha;stamp=s.stamp;metrics=s.metrics

def save(path,value):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=p.json_default),encoding='utf8')
    os.replace(tmp,path)

def arrays(path,**values):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**values)

def scene(phase,key):
    if phase=='original':return key
    parent=core.OLD if phase=='external' else core.OUT/'fresh'
    return read(parent/'contract.json')['datasets'][key]['source_scene']

def public_cases(phase):
    return original_jobs('original') if phase=='original' else read(READERS[phase]/'execution_contract.json')['public_cases']

def target_cases(phase):
    return r.cases() if phase=='original' else read(READERS[phase]/'execution_contract.json')['target_cases']

def bank(phase,key,ep):
    ep=str(float(ep));sc=scene(phase,key)
    if phase!='original':return read(READERS[phase]/'execution_contract.json')['auxiliary_library'][key][ep]
    result={}
    for name in PARTNERS:
        if name in ('GLS','Scalar-D10'):cf=read(c.OUT/'chosen.json')['policies'][sc][ep][name]
        elif name==r.t.METHOD:cf=read(q.OUT/'controls_chosen.json')['policies'][sc][ep][name]
        elif name.startswith('previous'):cf=read(r.x.OUT/'previous_chosen.json')['policies'][sc][ep][name]
        else:cf=read(q.OUT/'chosen.json')['policies'][sc][ep][name]
        result[name]=cf
    return result

def inherited(phase,key,ep):
    ep=str(float(ep))
    if phase=='original':return read(ANCHOR/'policies.json')['policies'][key][ep]
    path=core.OUT/'external/policies.json' if phase=='external' else READERS[phase]/'repair_policies.json'
    z=read(path)['policies'][key][ep]
    return dict(inherited=z['inherited'],weight=z['weights']['Anchor-only'])

def get_public(phase,case):
    if phase=='original':return public_inputs('original',case)
    folder=READERS[phase];tag=r.label(case)
    pk=packet(folder/f'public_packets/{tag}.npz');val=packet(folder/f'public_results/{tag}.npz')
    return pk,val['Base'],val['truth']

def get_target(phase,case):
    tag=r.label(case)
    if phase=='original':
        contract=read(r.OUT/'contract.json');asset=contract['assets'][tag]
        raw=packet(ROOT/asset['packet']);inp=r.infer_inputs(case[0],raw)
        for key in ('pvar','start','prior_seed'):
            if key in raw:inp[key]=raw[key]
        old=packet(r.OUT/f'results/{tag}.npz');fixed=packet(ANCHOR/f'target/{tag}.npz')
        bd=r.bounds(case[0]);eps=float(contract['worlds'][case[-1]]['eps'])
        inp['std']=bd['std'];base=old['our'];truth=old['truth']
        refs={'Base':base,'our-002':old['public_pair'],'our-anchor':fixed['our']}
        return inp,base,truth,refs,eps
    path=READERS[phase];inp=packet(path/f'target_packets/{tag}.npz')
    old=packet(path/f'target_results/{tag}.npz')
    fixed=packet((core.OUT/'external/target' if phase=='external' else path/'target_results')/f'{tag}.npz')
    refs={k:old[k] for k in ('Base','public','TIME-DMF','TTDI','PCKV-GRR+public-prior','Scalar-D10')}
    refs.update({'our-002':old['our'] if phase=='external' else old['our-002'],'our-anchor':fixed['Anchor-only']})
    return inp,old['Base'],old['truth'],refs,float(case[-1])

def clean_input(pk):
    z={k:np.asarray(pk[k]) for k in u.ALLOWLIST}
    z['pvar']=np.asarray(pk['pvar']) if 'pvar' in pk else np.maximum(.03,np.mean(z['errors']**2,axis=(0,3)))
    for key in ('counts','ng','mu','rad','centers','errors','pvar','lo','hi'):
        if not np.isfinite(z[key]).all():raise ValueError('Nonfinite input '+key)
    assert np.all(z['counts']>=0) and np.all(z['counts'].sum(-1)==z['ng'])
    assert np.all(z['ng']>0) and np.all(z['rad']>0) and np.all(z['hi']>=z['lo'])
    return z

def bounded(x,pk):return np.clip(x,pk['lo'][:,None,None],pk['hi'][:,None,None])

def mix(base,aux,weight,pk):
    assert np.isfinite(weight) and 0<=weight<=1
    return bounded(base+weight*(aux-base),pk)

def choose_weight(bs,aa,ys):
    e=np.concatenate([(b-y).ravel() for b,y in zip(bs,ys)])
    d=np.concatenate([(a-b).ravel() for a,b in zip(aa,bs)])
    v=float(np.mean(e*e));cross=float(np.mean(e*d));var=float(np.mean(d*d));den=var+.05*v
    w=float(np.clip(-cross/den,0,1)) if den else 0.
    return dict(weight=w,public_objective=float(np.mean((e+w*d)**2)+.05*v*w*w),cross=cross,disagreement=var,base_mse=v)
