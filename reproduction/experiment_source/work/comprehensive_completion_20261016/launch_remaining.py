"""Resume-safe orchestration; selection is completed before target execution."""
from pathlib import Path
import subprocess,sys,os,json,time,argparse
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/comprehensive_completion_20261016';CODE=Path(__file__).parent
os.environ['PYTHONPATH']=';'.join(str(ROOT/p) for p in ['work/proposal/runtime','work/proposal/lp_runtime_v117','work/upgrade/runtime_portable'])
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
def serial(script,mode):
    subprocess.run([sys.executable,str(CODE/script),mode],cwd=ROOT,check=True)
def run(script,prefix,mode,n):
    jobs=[]
    for i in range(n):
        f=open(OUT/f'logs/{prefix}_{mode}_{i}.log','w',encoding='utf8')
        p=subprocess.Popen([sys.executable,str(CODE/script),mode,'--chunk',str(i),'--chunks',str(n)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));jobs.append((p,f))
    codes=[p.wait() for p,f in jobs]
    for p,f in jobs:f.close()
    assert codes==[0]*n,(mode,codes)
    print(prefix,mode,'COMPLETE',flush=True)
ap=argparse.ArgumentParser();ap.add_argument('suite',choices=['stress','channels','adaptive']);a=ap.parse_args();beg=time.time()
if a.suite=='stress':
    s='forecast_stress.py';serial(s,'register');run(s,'stress','public',6);serial(s,'select');run(s,'stress','target',6)
elif a.suite=='channels':
    s='channel_validation.py';serial(s,'prepare');run(s,'channels','train',3);run(s,'channels','public',8);serial(s,'select');serial(s,'contexts');run(s,'channels','target',8)
else:
    s='adaptive_final.py';serial(s,'register');run(s,'adaptive','target',4)
(OUT/f'{a.suite}_execution.json').write_text(json.dumps(dict(complete=True,seconds=time.time()-beg)),encoding='utf8')
print(a.suite,'ALL COMPLETE',flush=True)
