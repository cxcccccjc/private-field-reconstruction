from common import *
from experiment_io import save_json
import pandas as pd,json,time,argparse

SCENES=['beijing','metro','occupancy']
OUT=B.parents[1]/'outputs'/'upgrade'

def load_complete(name,expected):
 path=B/'results'/name
 meta=json.loads((path/'run.json').read_text())
 assert meta['source_unchanged'],name+' source changed'
 d=pd.read_csv(path/'metrics.csv');assert len(d)==expected,(name,len(d),expected)
 return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 def read(name,n):return pd.read_csv(B/'results'/name/'metrics.csv') if args.partial else load_complete(name,n)
 main=pd.concat([read('confirmatory_v4_'+s,378) for s in SCENES],ignore_index=True)
 grid=pd.concat([read('grid_v4_'+s,270) for s in SCENES],ignore_index=True)
 combined=pd.concat([main,grid],ignore_index=True)
 # Main method stays the fixed, fully specified ten-symbol protocol. The
 # public-covariance design selector is evaluated as an optional extension.
 combined.to_csv(OUT/'main_metrics.csv',index=False)
 means=combined.groupby(['scene','world','method']).rmse.agg(['mean','std','count']).reset_index()
 means.to_csv(OUT/'main_summary.csv',index=False)
 aggregate=combined.groupby(['scene','method']).rmse.agg(['mean','std','count']).reset_index()
 aggregate.to_csv(OUT/'scene_summary.csv',index=False)
 base_names=['OSCAR','TIME-DMF','TTDI','PCKV-GRR (7 cells)','PCKV-GRR+public-prior (7 cells)','OSCAR+public-context (4 cells)','OSCAR+public-context (8 cells)']
 peers=means[means.method.isin(base_names)].pivot(index=['scene','world'],columns='method',values='mean')
 our=means[means.method=='our'].set_index(['scene','world'])['mean']
 comparison=peers.copy();comparison['our']=our;comparison['best_paper_baseline']=peers.min(axis=1);comparison['gain_vs_best']=(comparison.best_paper_baseline-comparison.our)/comparison.best_paper_baseline
 comparison.to_csv(OUT/'comparison_by_regime.csv')
 paired=[];rng=np.random.default_rng(12777)
 for scene in SCENES:
  table=combined[combined.scene==scene].pivot(index=['seed','block','world'],columns='method',values='rmse')
  for name in base_names+['TIME-DMF+views','TTDI+views','our (16 symbols)']:
   if name not in table:continue
   t=table[['our',name]].dropna();diff=t[name]-t['our'];gain=(t[name].mean()-t['our'].mean())/t[name].mean()
   # Descriptive uncertainty conditional on three reference episodes; resample
   # episode clusters, then the three seeds. Worlds are retained as a block.
   boot=[];blocks=sorted(set(t.index.get_level_values('block')));seeds=sorted(set(t.index.get_level_values('seed')))
   if len(blocks)==3 and len(seeds)==3:
    for _ in range(2000):
     ds=[]
     for b in rng.choice(blocks,3):
      for z in rng.choice(seeds,3):
       try:ds.extend(diff.xs((z,b),level=['seed','block']).to_numpy())
       except KeyError:pass
     if ds:boot.append(np.mean(ds))
   paired.append(dict(scene=scene,baseline=name,mean_difference=float(diff.mean()),fraction_case_wins=float((diff>0).mean()),relative_gain=float(gain),
    cluster_ci_low=float(np.quantile(boot,.025)) if boot else None,cluster_ci_high=float(np.quantile(boot,.975)) if boot else None,
    uncertainty_scope='conditional on these three reference episodes; not population-level significance'))
 save_json(OUT/'paired_comparisons.json',paired)
 if not args.partial:
  ab=pd.concat([load_complete('ablation_v4_'+s,180) for s in SCENES]);ab.to_csv(OUT/'ablation_metrics.csv',index=False)
  joined=ab.merge(main[main.method=='our'][['scene','seed','block','world','rmse']],on=['scene','seed','block','world'],suffixes=('','_our'))
  joined['relative_error_change']=joined.rmse/joined.rmse_our-1
  joined.groupby(['scene','world','method']).agg(rmse=('rmse','mean'),relative_change=('relative_error_change','mean'),n=('rmse','count')).reset_index().to_csv(OUT/'ablation_summary.csv',index=False)
  for name,expected,target in [('stress_v3',162,'stress_metrics.csv'),('native_private_tracks',81,'native_scope_metrics.csv'),('measurement_design_probe',540,'measurement_design_metrics.csv')]:
   load_complete(name,expected).to_csv(OUT/target,index=False)
  policy=load_complete('adaptive_acquisition_v4',162);policy.to_csv(OUT/'design_selector_metrics.csv',index=False)
  ps=policy.merge(main[main.method=='our'][['scene','seed','block','world','rmse']],on=['scene','seed','block','world'],suffixes=('','_fixed10'))
  ps.groupby('scene').agg(selector=('rmse','mean'),fixed10=('rmse_fixed10','mean'),fraction16=('fraction16','mean')).to_csv(OUT/'design_selector_summary.csv')
 print('SUMMARY',aggregate.to_string(index=False),flush=True)
 print('WINS',int((comparison.gain_vs_best>0).sum()),'/',len(comparison),flush=True)
 print(comparison[['our','best_paper_baseline','gain_vs_best']].to_string(),flush=True)

if __name__=='__main__':main()
