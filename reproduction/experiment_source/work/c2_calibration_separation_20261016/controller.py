"""Independent local workers with file logs (no Windows named-pipe pool)."""
from pathlib import Path
import subprocess,sys,time,json,os
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/c2_calibration_separation_20261016'
mode=sys.argv[1];workers=int(sys.argv[2]) if len(sys.argv)>2 else 8
assert mode in ['public','target']
(OUT/'logs').mkdir(exist_ok=True)
begin=time.perf_counter();running=[]
for k in range(workers):
    f=(OUT/'logs'/f'{mode}_{k}.log').open('w',encoding='utf8')
    proc=subprocess.Popen([sys.executable,str(Path(__file__).with_name('experiment.py')),'worker-'+mode,'--chunk',str(k),'--chunks',str(workers)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    running.append((proc,f))
print('STARTED',mode,[p.pid for p,f in running],flush=True)
while any(p.poll() is None for p,f in running):
    done=len(list((OUT/mode).glob('*.json'))) if (OUT/mode).exists() else 0
    print('PROGRESS',mode,done,'cases','active',sum(p.poll() is None for p,f in running),'seconds',round(time.perf_counter()-begin),flush=True)
    time.sleep(30)
codes=[p.returncode for p,f in running]
for p,f in running:f.close()
done=len(list((OUT/mode).glob('*.json')))
summary=dict(completed=done,expected=96 if mode=='public' else 1800,exit_codes=codes,seconds=time.perf_counter()-begin)
(OUT/f'{mode}_completion.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print('COMPLETED',json.dumps(summary),flush=True)
assert all(c==0 for c in codes) and done==summary['expected']
