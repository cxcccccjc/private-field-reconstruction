from pathlib import Path
import subprocess,sys,time,json,datetime
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'outputs/constraint_repair_20261015';BASE=OUT/'fresh/external'

def one(script,mode):
    log=OUT/f'logs/orchestrated_{script}_{mode}.log'
    with log.open('w',encoding='utf8') as f:
        subprocess.run([sys.executable,'-X','utf8',str(HERE/(script+'.py')),mode],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    print('COMPLETE',script,mode,flush=True)

def launch(script,mode,n):
    procs=[]
    for chunk in range(n):
        log=OUT/f'logs/{script}_{mode}_fresh_{chunk}.log'
        with log.open('w',encoding='utf8') as f:
            proc=subprocess.Popen([sys.executable,'-X','utf8',str(HERE/(script+'.py')),mode,'--chunk',str(chunk),'--chunks',str(n)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        procs.append(proc)
    return procs

def waitcount(folder,n):
    while len(list((BASE/folder).glob('*.json')))!=n:time.sleep(5)

if __name__=='__main__':
    waitcount('public_results',160);one('fresh','select')
    jobs=launch('fresh','repair_public',6)
    for p in jobs:assert p.wait()==0
    one('fresh','repair_select')
    waitcount('strict_public',160);one('fresh_strict','select')
    one('fresh','contexts')
    jobs=launch('fresh','target',8)+launch('fresh_strict','strict_target',4)
    print('FRESH TARGETS RUNNING; all policies frozen',flush=True)
    for p in jobs:assert p.wait()==0
    assert len(list((BASE/'target_results').glob('*.json')))==464
    assert len(list((BASE/'gls_reselected').glob('*.json')))==464
    (OUT/'fresh_complete.json').write_text(json.dumps(dict(complete=True,cases=464,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())),encoding='utf8')
    print('ALL FRESH TARGETS COMPLETE',flush=True)
