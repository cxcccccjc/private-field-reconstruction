"""Same-selection-block comparator check, separate from frozen-eight controls."""
from analyze import *
blocks=pd.read_csv(OUT/'block_metrics.csv');rows=[]
methods=['split_4_4','split_4_4 / GLS','split_4_4 / Scalar-D10']
for L in [4,1,2,8]:
    rng=np.random.default_rng(2026101617+L)
    for sc in SCENES:
        z=blocks[blocks.scene==sc].pivot(index='block',columns=['condition','method'],values='rmse').reindex(index=range(20),columns=pd.MultiIndex.from_product([CONDS,methods])).to_numpy().reshape(20,6,3)
        boot=(block_weights(rng,20000,20,L)@z.reshape(20,-1)).reshape(20000,6,3)
        for j,ref in enumerate(methods[1:],1):
            for ci,co in list(enumerate(CONDS))+[(None,'scene-average')]:
                bm=z[:,:,j].mean() if ci is None else z[:,ci,j].mean()
                nm=z[:,:,0].mean() if ci is None else z[:,ci,0].mean()
                bd=boot[:,:,j].mean(1) if ci is None else boot[:,ci,j]
                nd=boot[:,:,0].mean(1) if ci is None else boot[:,ci,0]
                d=100*(1-nd/bd);lo,hi=np.percentile(d,[2.5,97.5])
                rows.append(dict(scene=sc,condition=co,reference=ref,block_length=L,our_split_mean=nm,reference_mean=bm,reduction_pct=100*(1-nm/bm),ci_low=lo,ci_high=hi,status=status(lo,hi)))
pd.DataFrame(rows).to_csv(OUT/'same_selection_controls.csv',index=False)
print(pd.DataFrame(rows).query('condition=="scene-average" and block_length==4').to_string(index=False))
