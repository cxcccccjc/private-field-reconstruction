from runtime import *
import argparse
def analyze(holdout=False):
    folders=['holdout'] if holdout else ['original','external','fresh'];rows=[];trips=[]
    for folder in folders:
        for path in sorted((OUT/'guard'/folder).glob('*.json')):
            z=read(path);meta=z['meta'];trips.append(dict(meta,tripped_sites=z['tripped_sites'],site_episodes=z['site_episodes']))
            for name,v in z['metrics'].items():rows.append(dict(meta,method=name,**v))
    df=pd.DataFrame(rows);prefix='guard_holdout' if holdout else 'guard_regression'
    df.to_csv(OUT/f'analysis/{prefix}_cases.csv',index=False)
    pd.DataFrame(trips).to_csv(OUT/f'analysis/{prefix}_trips.csv',index=False)
    base=pd.read_csv(OUT/f'analysis/{"holdout_all_metrics" if holdout else "all_metrics"}.csv')
    if holdout:base['condition']='eps'+base.eps.astype(int).astype(str)
    joined=pd.concat([base,df],ignore_index=True)
    keys=['phase','dataset','eps','condition','method'];mm=['rmse','mae','mse','physical_rmse','shape_rmse','increment_rmse']
    means=joined.groupby(keys,as_index=False)[mm].mean();means.to_csv(OUT/f'analysis/{prefix}_means.csv',index=False)
    summary=dict(tripped_site_inputs=int(pd.DataFrame(trips).tripped_sites.sum()),site_inputs=int(pd.DataFrame(trips).site_episodes.sum()),cases=len(trips))
    if not holdout:
        ends=means[(means.phase!='original')|means.condition.isin(['Base','epsilon1'])]
        print(ends[ends.method.isin(['our-completed','our-guarded','GLS','Guard-to-persistence'])].pivot(index=['dataset','eps'],columns='method',values='rmse').round(6).to_string())
        orig=means[means.phase=='original'].pivot(index=['dataset','condition'],columns='method',values='rmse');reg=100*(orig['our-guarded']/orig['our-anchor']-1)
        summary.update(original_mean_regression=float(reg.mean()),original_worst_cell_regression=float(reg.max()),preservation_screen_pass=bool(reg.mean()<=2 and reg.max()<=5))
        for ep in [1.,4.]:
            part=joined[(joined.dataset=='indoor_co2')&(joined.eps==ep)&joined.method.isin(['our-completed','our-guarded','GLS','Guard-to-persistence'])]
            print('SML',ep,part.groupby('method').rmse.agg(['mean','max']).to_string())
    save(OUT/f'analysis/{prefix}_summary.json',summary);print(json.dumps(summary))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--holdout',action='store_true');a=ap.parse_args();analyze(a.holdout)
