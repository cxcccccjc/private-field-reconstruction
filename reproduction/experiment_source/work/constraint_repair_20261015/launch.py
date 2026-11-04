from pathlib import Path
import sys,subprocess,json,datetime
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/constraint_repair_20261015'
if __name__=='__main__':
    script,mode,phase=sys.argv[1:4];workers=int(sys.argv[4]) if len(sys.argv)>4 else 6
    logdir=OUT/'logs';logdir.mkdir(parents=True,exist_ok=True);jobs=[]
    for chunk in range(workers):
        logfile=logdir/f'{script}_{mode}_{phase}_{chunk}.log'
        cmd=[sys.executable,'-X','utf8',str(Path(__file__).with_name(script+'.py')),mode,'--phase',phase,'--chunk',str(chunk),'--chunks',str(workers)]
        with logfile.open('w',encoding='utf8') as f:proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        jobs.append(dict(pid=proc.pid,command=cmd,log=str(logfile.relative_to(ROOT))))
    rec=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=jobs)
    (logdir/f'{script}_{mode}_{phase}_launch.json').write_text(json.dumps(rec,indent=2),encoding='utf8');print(json.dumps(rec))
