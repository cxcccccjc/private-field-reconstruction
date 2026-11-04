from pathlib import Path
import subprocess,sys,os,json,time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/comprehensive_completion_20261016';CODE=Path(__file__).parent
os.environ['PYTHONPATH']=';'.join(str(ROOT/p) for p in ['work/proposal/runtime','work/proposal/lp_runtime_v117','work/upgrade/runtime_portable'])
def run(mode,n):
    jobs=[]
    for i in range(n):
        f=open(OUT/f'logs/components_{mode}_{i}.log','w',encoding='utf8')
        z=subprocess.Popen([sys.executable,str(CODE/'components.py'),mode,'--chunk',str(i),'--chunks',str(n)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));jobs.append((z,f))
    codes=[z.wait() for z,f in jobs]
    for z,f in jobs:f.close()
    assert codes==[0]*n,(mode,codes)
beg=time.time()
subprocess.run([sys.executable,str(CODE/'components.py'),'register'],cwd=ROOT,check=True)
run('native',2);run('public',4)
subprocess.run([sys.executable,str(CODE/'components.py'),'select'],cwd=ROOT,check=True)
run('target',4)
(OUT/'components_execution.json').write_text(json.dumps(dict(complete=True,seconds=time.time()-beg)),encoding='utf8')
print('COMPONENTS COMPLETE',flush=True)
