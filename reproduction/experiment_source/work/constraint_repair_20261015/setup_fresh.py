"""Create isolated copies of the registered external evaluator, never mutate legacy globals."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'outputs/constraint_repair_20261015'
source=HERE.parent/'reviewer_completion_20261015'

def run():
    cfg=json.loads((OUT/'contract.json').read_text('utf8'));legacy=json.loads((ROOT/'outputs/reviewer_completion_20261015/contract.json').read_text('utf8'))
    fresh=dict(datasets={k:dict(source_scene=z['scene'],physical_bounds=z['bounds'],variable=z['field'],missing_value=None,
        title=z['title'],url=z['url'],uci=z['uci'],units=z['units']) for k,z in cfg['new_sources'].items()},
        predictors=legacy['predictors'],reports=dict(legacy['reports'],seed_root=2026101527),
        registration_parent=str(OUT/'contract.json'),purpose='Independent source confirmation of fixed constraint repair; no target-based choices.')
    path=OUT/'fresh/contract.json'
    if path.exists():assert json.loads(path.read_text('utf8'))==fresh
    else:path.write_text(json.dumps(fresh,indent=2),encoding='utf8')
    runtime='''from core import s
from supplement_runtime import *
OUT=ROOT/'outputs/constraint_repair_20261015/fresh'
def save(path,obj):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=p.json_default),encoding='utf8')
'''
    (HERE/'fresh_runtime.py').write_text(runtime,encoding='utf8')
    text=(source/'external_data.py').read_text('utf8').replace('from supplement_runtime import *','from fresh_runtime import *')
    start=text.index("            if key=='air_italy':");end=text.index('        val=val.copy()',start)
    parser='''            if key=='bike':
                df=pd.read_csv(io.BytesIO(z.read('hour.csv')))
                ix=pd.to_datetime(df['dteday'])+pd.to_timedelta(df['hr'],unit='h')
                val=pd.to_numeric(df['cnt'],errors='coerce').to_numpy(float)
            elif key=='outdoor_temperature':
                name=next(n for n in z.namelist() if n.lower().endswith('.csv'))
                df=pd.read_csv(io.BytesIO(z.read(name)))
                ix=pd.to_datetime(df['date'],errors='coerce')
                val=pd.to_numeric(df['T6'],errors='coerce').to_numpy(float)
            else:
                frames=[]
                for name in sorted(z.namelist()):
                    if not name.endswith('.txt'):continue
                    content=z.read(name).decode('utf8');names=[v.split(':',1)[1] for v in content.splitlines()[0].lstrip('#').split()]
                    frames.append(pd.read_csv(io.StringIO(content),sep=r'\\s+',comment='#',header=None,names=names))
                df=pd.concat(frames,ignore_index=True)
                ix=pd.to_datetime(df['Date']+' '+df['Time'],format='%d/%m/%Y %H:%M',errors='coerce')
                val=pd.to_numeric(df['CO2_Comedor_Sensor'],errors='coerce').to_numpy(float)
'''
    text=text[:start]+parser+text[end:];text=text.replace("OUT/f'external/raw/{key}.zip'","OUT/f'raw/{key}.zip'")
    text=text.replace("ap.add_argument('mode');","ap.add_argument('mode');ap.add_argument('--phase',default='fresh');")
    (HERE/'fresh_data.py').write_text(text,encoding='utf8')
    text=(source/'external.py').read_text('utf8').replace('from supplement_runtime import *','from fresh_runtime import *').replace('from external_data import load','from fresh_data import load')
    text=text.replace('import argparse','import argparse\nimport core\nfrom regression import make_aux, assemble, weight, VARIANTS')
    text=text.replace("ap.add_argument('mode');","ap.add_argument('mode');ap.add_argument('--phase',default='fresh');")
    # Legacy public selection and controls remain exactly as before. Repair only its chosen partner.
    addition='''
def repair_public(chunk,chunks):
    cfg=read(OUT/'external/execution_contract.json');pol=read(OUT/'external/policies.json')['policies']
    for j,ca in enumerate(cfg['public_cases'][chunk::chunks]):
        key,se,rep,b,eps=ca;dst=OUT/f'external/repair_public/{label(ca)}.json'
        if dst.exists():continue
        inp=packet(OUT/f'external/public_packets/{label(ca)}.npz');sc=read(OUT/'contract.json')['datasets'][key]['source_scene']
        preds,diags=make_aux(inp,sc,eps,pol[key][str(eps)]['our'],list(VARIANTS))
        dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst.with_suffix('.npz'),**preds)
        save(dst,dict(case=ca,diagnostics=diags));print('REPAIR PUBLIC',chunk,j,label(ca),flush=True)

def repair_select():
    dst=OUT/'external/repair_policies.json'
    if dst.exists():return
    assert not list((OUT/'external/target_contexts').glob('*'))
    cfg=read(OUT/'external/execution_contract.json');old=read(OUT/'external/policies.json')['policies'];policies={}
    for key in old:
        policies[key]={}
        for eps in [1.,4.]:
            cs=[ca for ca in cfg['public_cases'] if ca[0]==key and ca[-1]==eps]
            vals=[packet(OUT/f'external/public_results/{label(ca)}.npz') for ca in cs]
            ins=[packet(OUT/f'external/public_packets/{label(ca)}.npz') for ca in cs]
            aux=[packet(OUT/f'external/repair_public/{label(ca)}.npz') for ca in cs]
            pol=dict(inherited=old[key][str(eps)]['our'],weights={})
            for name,(a,k,h) in VARIANTS.items():
                base=[core.guarded_base(v['Base'],inp,k) if h else v['Base'] for v,inp in zip(vals,ins)]
                pol['weights'][name]=weight(base,[z[name] for z in aux],[z['truth'] for z in vals])
            policies[key][str(eps)]=pol
    save(dst,dict(frozen_utc=stamp(),policies=policies,target_contexts_exist=False,
        core_sha=sha(Path(core.__file__)),legacy_policy_sha=sha(OUT/'external/policies.json'),
        code_hashes={v.name:sha(v) for v in Path(__file__).parent.glob('*.py')}))
    print('FRESH REPAIR POLICIES FROZEN BEFORE TARGET',flush=True)

'''
    idx=text.index("if __name__=='__main__':");text=text[:idx]+addition+text[idx:]
    text=text.replace("    elif a.mode=='target':run_target(a.chunk,a.chunks)","    elif a.mode=='target':run_target(a.chunk,a.chunks)\n    elif a.mode=='repair_public':repair_public(a.chunk,a.chunks)\n    elif a.mode=='repair_select':repair_select()")
    text=text.replace("def target_contexts():\n", "def target_contexts():\n    frozen=read(OUT/'external/repair_policies.json');assert frozen['core_sha']==sha(Path(core.__file__))\n")
    needle="        preds['Scalar-D10'],diags['Scalar-D10']=fit_candidate"
    insert="""        repair=read(OUT/'external/repair_policies.json');assert repair['core_sha']==sha(Path(core.__file__))
        rp=repair['policies'][key][str(eps)];aux,ddg=make_aux(pk,sc,eps,rp['inherited'],list(VARIANTS))
        preds.update(assemble(preds['Base'],aux,preds['our'],pk,rp));diags['repair']=ddg
"""
    text=text.replace(needle,insert+needle)
    text=text.replace("seconds=time.perf_counter()-t0,policy_sha=sha(OUT/'external/policies.json')))","seconds=time.perf_counter()-t0,policy_sha=sha(OUT/'external/policies.json'),repair_policy_sha=sha(OUT/'external/repair_policies.json')))")
    (HERE/'fresh.py').write_text(text,encoding='utf8')
    print('Isolated fresh evaluator generated. No inherited output roots modified.')

if __name__=='__main__':run()
