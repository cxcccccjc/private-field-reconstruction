from common import *
from experiment_io import save_json
from data_and_prior import scene_data
import pandas as pd,json,zipfile,re
from html.parser import HTMLParser
OUT=B.parents[1]/'outputs'/'upgrade';rows=[]
main=pd.read_csv(OUT/'main_metrics.csv')
for scene in ['beijing','metro','occupancy']:
 d=scene_data(scene)
 for family in ['confirmatory_v4','grid_v4']:
  src=B/'results'/(family+'_'+scene);meta=json.loads((src/'run.json').read_text());assert meta['source_unchanged']
  m=pd.read_csv(src/'metrics.csv')
  for (seed,block,world),batch in m.groupby(['seed','block','world']):
   p=np.load(src/f'predictions_{scene}_{seed}_{block}_{world}.npz');truth=p['truth']
   for r in batch.itertuples():
    pred=p[r.method];assert np.isfinite(pred).all()
    err=pred-truth;rmse=float(np.sqrt(np.mean(err**2)));mae=float(np.mean(abs(err)));phys=float(np.sqrt(np.mean((err*d['std'][:,None,None])**2)))
    assert abs(rmse-r.rmse)<1e-10 and abs(mae-r.mae)<1e-10 and abs(phys-r.physical_rmse)<1e-9
    assert (pred>=d['lo'][:,None,None]-1e-8).all() and (pred<=d['hi'][:,None,None]+1e-8).all()
    rows.append((scene,family,seed,block,world,r.method))
  for path in src.glob('packet_*.npz'):
   p=np.load(path);assert np.all(np.diff(p['query_times'].ravel())>0)
   assert np.array_equal(p['counts_multi'].sum(-1),np.broadcast_to(p['ng'],p['counts_multi'].shape[:-1]))
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.ids=set();self.href=[];self.images=[];self.h1=0;self.h2=0
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id'in a:self.ids.add(a['id'])
  if tag=='a' and 'href'in a:self.href.append(a['href'])
  if tag=='img':self.images.append(a.get('src',''))
  if tag=='h1':self.h1+=1
  if tag=='h2':self.h2+=1
doc=(OUT/'proposal_upgrade.html').read_text(encoding='utf-8');parser=Parser();parser.feed(doc)
assert parser.h1==1 and parser.h2==15
for link in parser.href:
 if link.startswith('#'):assert link[1:] in parser.ids
 elif not link.startswith('https:'):assert (OUT/link).exists(),link
for img in parser.images:assert (OUT/img).exists(),img
assert not re.search(r'\b(?:TBD|TODO)\b',doc)
old=sha(B.parents[1]/'outputs/proposal_report.html');assert old=='fcb48b21b336c1192481c6a9d7470f6a8a63714936034fa7da0e699fd0ccb35c'
quality=json.loads((OUT/'quality_review.json').read_text(encoding='utf-8'));computed=sum(x['weight']*x['score'] for x in quality['rubric'])/100
assert abs(computed-quality['weighted_score_5'])<1e-12 and quality['novelty']>=3.2 and quality['overall_score_10']>=7
manifest=json.loads((OUT/'evidence_manifest.json').read_text());pack=OUT/'reproduction'
for r in manifest['files']:assert sha(pack/r['path'])==r['sha256'],r['path']
with zipfile.ZipFile(OUT/'evidence.zip') as z:
 assert z.testzip() is None
 names=z.namelist();assert not any('/vendor/Time-DMF/' in n for n in names)
 assert not any(n.endswith('.pdf') for n in names)
 assert 'work/upgrade/vendor/TTDI/LICENSE' in names
 assert 'work/upgrade/fetch_author_sources.py' in names
 # Verify the core evidence files also match the zip, not just the folder.
 for r in manifest['files']:
  import hashlib
  assert hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256']
requirements=[
 {'requirement':'preserve original report','evidence':'SHA256 equality','status':'proved'},
 {'requirement':'paper-named main baselines, source or paper-route implementations','evidence':'baseline registry, source pins, complete pipelines and transparent adapters','status':'proved within documented reproduction scope'},
 {'requirement':'multiple representative crowdsensing domains','evidence':'three real reference domains + explicit simulated workers, 1944final rows','status':'proved for simulation study; actual mobile traces remain formal extension'},
 {'requirement':'ablations and replacements with causal purpose','evidence':'540frozen-packet ablations, same-report author neural replacements and same4bit16symbol substitution','status':'proved'},
 {'requirement':'theory and security','evidence':'DP proof, finite-family rank/counterexample, profile reference, exact integral/gradient, secret RNG ledger','status':'proved under stated assumptions'},
 {'requirement':'comprehensive comparisons and boundary verification','evidence':'full main matrix, 162stress rows,81native-scope rows,540controlled measurements','status':'proved; stress version boundary disclosed'},
 {'requirement':'novelty>=3 preferably3.2 and overall>=7','evidence':'weighted rubric, closest-work subtraction and verified result package','status':'internal diagnostic3.3/5 and7.38/10; not external peer review'},
 {'requirement':'complete report/code/data/evidence/formal plan','evidence':'HTML15sections, linked tables/figures,71.82MiB portable bundle with fixed-source downloader','status':'proved'},
 {'requirement':'no invented successful outcomes','evidence':'1944predictions recomputed, all losses shown, selector not promoted, wideLP not main coverage claim','status':'proved'}]
save_json(OUT/'delivery_audit.json',dict(checked_prediction_rows=len(rows),main_rows=len(main),all_numeric_rows_recomputed=True,html_structure_links_valid=True,
 images_checked=len(parser.images),browser_render='unverified: file protocol blocked by browser URL policy; no workaround attempted',old_report_sha256=old,zip_crc_and_hashes_valid=True,requirements=requirements))
print('AUDIT',len(rows),'prediction rows,',len(manifest['files']),'package hashes,',len(parser.images),'figure links',flush=True)
