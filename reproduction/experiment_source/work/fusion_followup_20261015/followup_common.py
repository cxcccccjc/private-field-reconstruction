"""Continuation after the completed one-hour experiment. Prior artifacts are read-only."""
from pathlib import Path
import os, sys, json, importlib.util, time
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/fusion_followup_20261015'
HOUR=ROOT/'outputs/confirmation_hour1_20261015'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
r=module('followup_frozen_pair',ROOT/'work/pair_primary_round1/run.py')
np,q,u,e,t,d,p=r.np,r.q,r.u,r.e,r.t,r.d,r.d.p
p.torch.set_num_threads(1)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=p.json_default),encoding='utf-8')
def packet(path):return r.packet(path)
def metrics(pred,truth):
    err=pred-truth
    return dict(rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),mse=float(np.mean(err**2)),
                p95_absolute_error=float(np.quantile(abs(err),.95)),max_absolute_error=float(np.max(abs(err))))
def frozen():return read(HOUR/'contract.json')
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
