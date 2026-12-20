from common import *
import json, csv, shutil, time

def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)

def save_json(path,x):
 Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=serial),encoding='utf-8')

def begin_run(tag,config):
 out=B/'results'/tag;out.mkdir(parents=True,exist_ok=True)
 files=sorted(B.glob('*.py'));hashes={p.name:sha(p) for p in files}
 snap=out/'source';snap.mkdir(exist_ok=True)
 for p in files:shutil.copy2(p,snap/p.name)
 save_json(out/'lock.json',{**config,'source_hashes_at_start':hashes,'old_report_sha256':sha(B.parents[1]/'outputs/proposal_report.html'),'start_unix':time.time()})
 return out,hashes

def end_run(out,hashes,rows,start):
 actual={p:sha(B/p) for p in hashes}
 save_json(out/'run.json',dict(wall_seconds=time.time()-start,rows=len(rows),source_unchanged=actual==hashes,source_hashes_at_end=actual))
 assert actual==hashes,'Loaded source edited during this run; exclude from confirmatory evidence.'

def write_rows(path,rows):
 with Path(path).open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def query_times(d,start,T=8):
 out=((d['ts'][start:start+T]-d['ts'][start])/d['cadence'])[:,None]+d['duration'][start:start+T,None]*np.linspace(0,1,8)[None,:]
 assert np.all(np.diff(out.ravel())>0), 'Public query timestamps must be strictly increasing.'
 return out

def fresh_starts(d):
 # Metadata-only locations: 20%, 40%, 80% within the chronological test fold.
 # Exclude old first/middle/last development blocks, including their histories.
 n=len(d['y']);old=np.unique(np.linspace(d['ve']+10,n-9,3,dtype=int))
 valid=[]
 median=max(1.,float(np.median(np.diff(d['ts']))))
 for fraction in [.2,.4,.8]:
  target=int(d['ve']+fraction*(n-d['ve']))
  candidates=sorted(range(d['ve']+24,n-16),key=lambda s:abs(s-target))
  s=next(s for s in candidates if all(abs(s-o)>=24 for o in old) and all(abs(s-v)>=24 for v in valid) and np.max(np.diff(d['ts'][s-8:s+8]))<=4*median)
  valid.append(s)
 return valid
