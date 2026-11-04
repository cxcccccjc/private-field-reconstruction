"""Keep the original equal-cell estimand and temporal resampling protocol."""
from completion_env import *
an=module('retained_confirmation_statistics',ROOT/'work/confirmation_hour1_20261015/analyze.py')
dest=OUT/'analysis';df=pd.read_csv(dest/'replay_runs.csv');df=df[(df.suite=='confirmation')&df.method.isin(['Base','our'])].copy()
ct=read(HOUR/'contract.json');df['world']=df.condition.map({v:i for i,v in enumerate(ct['world_names'])});df['start']=[ct['starts'][s][int(b)] for s,b in zip(df.scene,df.block)];df['method']=df.method.replace({'Base':'original'})
blocks=df.groupby(['scene','world','block','start','method'])[['rmse','mae','mse','shape_rmse','increment_rmse']].mean().reset_index()
overall=[];scenes=[];cells=[]
for metric in ['rmse','mae','mse','shape_rmse','increment_rmse']:
    for L in ([4,1,2,8] if metric in ['rmse','mae'] else [4]):
        o_,s_,c_=an.block_bootstrap(blocks,metric,L);overall.append(o_);scenes+=s_;cells+=c_
pd.DataFrame(overall).to_csv(dest/'confirmation_bootstrap_overall.csv',index=False)
pd.DataFrame(scenes).to_csv(dest/'confirmation_bootstrap_scenes.csv',index=False)
pd.DataFrame(cells).to_csv(dest/'confirmation_bootstrap_cells.csv',index=False)
me=df.groupby(['scene','world','condition','method'])[['rmse','mae','mse','shape_rmse','increment_rmse']].mean().reset_index();me.to_csv(dest/'confirmation_cell_summary.csv',index=False)
gains=[]
for suite in ['confirmation','native','transfer','acquisition_mismatch','scaling']:
    z=pd.read_csv(dest/'replay_means.csv');z=z[(z.suite==suite)&z.method.isin(['our','Base'])]
    pv=z.pivot(index=['scene','eps','condition'],columns='method',values='rmse');g=100*(1-pv.our/pv.Base)
    gains.append(dict(suite=suite,equal_cell_reduction_pct=float(g.mean()),improving_cells=int((g>0).sum()),total_cells=len(g)))
pd.DataFrame(gains).to_csv(dest/'version_consistent_gains.csv',index=False)
print(pd.DataFrame(overall).to_string(index=False));print(pd.DataFrame(gains).to_string(index=False))
