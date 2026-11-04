from pathlib import Path
import subprocess,sys,json,datetime
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/reviewer_completion_20261015'
if __name__=='__main__':
    mode=sys.argv[1];workers=int(sys.argv[2]) if len(sys.argv)>2 else 6
    logdir=OUT/'logs';logdir.mkdir(parents=True,exist_ok=True);jobs=[]
    for chunk in range(workers):
        logfile=logdir/f'{mode}_{chunk}.log'
        script='old_gls.py' if mode=='old_gls' else 'external_data.py' if mode=='train' else 'strict_public.py' if mode.startswith('strict_') else 'external.py'
        command=[sys.executable,'-X','utf8',str(Path(__file__).with_name(script))]
        if mode!='old_gls':command.append(mode)
        command+=['--chunk',str(chunk),'--chunks',str(workers)]
        with logfile.open('w',encoding='utf8') as handle:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        jobs.append(dict(pid=proc.pid,command=command,log=str(logfile.relative_to(ROOT))))
    record=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=jobs)
    (logdir/f'{mode}_launch.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(json.dumps(record,indent=2))
