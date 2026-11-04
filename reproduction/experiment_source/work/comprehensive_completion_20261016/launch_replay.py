from pathlib import Path
import subprocess,sys,os,json,time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/comprehensive_completion_20261016';CODE=Path(__file__).parent
os.environ['PYTHONPATH']=';'.join(str(ROOT/p) for p in ['work/proposal/runtime','work/proposal/lp_runtime_v117','work/upgrade/runtime_portable'])
OUT.joinpath('logs').mkdir(parents=True,exist_ok=True)
def launch(mode,n):
    jobs=[]
    for i in range(n):
        f=open(OUT/f'logs/{mode}_{i}.log','w',encoding='utf8')
        p=subprocess.Popen([sys.executable,str(CODE/'replay.py'),mode,'--chunk',str(i),'--chunks',str(n)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        jobs.append((p,f))
    return jobs
beg=time.time();ep=launch('endpoints',12);pub=launch('public',4)
codes=[p.wait() for p,f in pub]
for p,f in pub:f.close()
assert codes==[0]*4,codes
subprocess.run([sys.executable,str(CODE/'replay.py'),'select'],cwd=ROOT,check=True)
bu=launch('budgets',4)
codes=[p.wait() for p,f in ep+bu]
for p,f in ep+bu:f.close()
(OUT/'replay_execution.json').write_text(json.dumps(dict(returncodes=codes,seconds=time.time()-beg,complete=all(x==0 for x in codes)),indent=2),encoding='utf8')
assert all(x==0 for x in codes),codes
print('FULL REPLAY FINISHED',round(time.time()-beg),'seconds',flush=True)
