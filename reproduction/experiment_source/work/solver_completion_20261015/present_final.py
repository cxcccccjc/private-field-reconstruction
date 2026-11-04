"""Measured final follow-up figures, keeping the adopted manuscript style."""
from present import *
import runpy

runpy.run_path(str(Path(__file__).with_name('present.py')),run_name='__main__')
hs.FIG=FIG;hs.style()
data=csv('final_stage_means.csv')
data=data[((data.scope=='regression')&(data.dataset=='indoor_co2'))|((data.scope=='temporal')&(data.dataset=='outdoor_temperature'))]
columns=[('regression','indoor_co2',e) for e in [1.,4.]]+[('temporal','outdoor_temperature',e) for e in [1.,4.]]
labels={'our-completed':'our (completed)','our-guarded':'our (guarded)',
        'Guard-to-persistence':'Guard-to-persistence','our-fallback':'our (context repair)',
        'Base-fallback':'Base','Auxiliary-fallback':'Auxiliary only','GLS-fallback':'GLS',
        'Scalar-D10-fallback':'Scalar-D10','TIME-DMF-fallback':'TIME-DMF',
        'TTDI-fallback':'TTDI','PCKV-GRR-fallback':'PCKV-GRR+prior',
        'Public persistence':'Public persistence'}
methods=list(labels)
pivot=data.set_index(['scope','dataset','eps','method'],verify_integrity=True).sort_index().rmse
rows=[['Method',r'\multicolumn{2}{c|}{SML2010 (regression)}',r'\multicolumn{2}{c|}{Outdoor temp. (new times)}'],
      [r'$\epsilon$','1','4','1','4']]
minimum={c:min(float(pivot.loc[(*c,m)]) for m in methods) for c in columns}
for m in methods:
    rows.append([labels[m]]+[fmt(float(pivot.loc[(*c,m)]),m=='our-fallback',abs(float(pivot.loc[(*c,m)])-minimum[c])<1e-12) for c in columns])
table('context_full',['l']+['r']*4,rows)

affected=csv('reencoded_affected_means.csv').set_index(['scope','dataset','eps','method']).rmse
am=[m for m in methods if m.endswith('-fallback')]
rows=[['Method',r'\multicolumn{2}{c|}{SML2010: 2 inputs / budget}',r'\multicolumn{2}{c|}{Outdoor: 8 inputs / budget}'],
      [r'$\epsilon$','1','4','1','4']]
mini={c:min(float(affected.loc[(*c,m)]) for m in am) for c in columns}
for m in am:rows.append([labels[m]]+[fmt(float(affected.loc[(*c,m)]),m=='our-fallback',abs(float(affected.loc[(*c,m)])-mini[c])<1e-12) for c in columns])
table('context_affected',['l']+['r']*4,rows)

sat=csv('reencoded_saturation.csv')
ss=sat.groupby(['scope','dataset','eps']).agg(old=('old_active_event_saturation','mean'),new=('new_active_event_saturation','mean'),ratio=('radius_ratio','mean'),n=('block','size'))
rows=[['Source',r'$\epsilon$','Inputs','Before (\\%)','After (\\%)','Radius ratio']]
for c in columns:
    z=ss.loc[c];rows.append(['SML2010' if c[1]=='indoor_co2' else 'Outdoor temp.',str(int(c[2])),str(int(z.n)),f'{100*z.old:.2f}',f'{100*z.new:.2f}',f'{z.ratio:.3f}'])
table('context_saturation',['l']+['r']*5,rows)

tails=csv('reencoded_tail.csv')
tails=tails[((tails.scope=='regression')&(tails.dataset=='indoor_co2'))|((tails.scope=='temporal')&(tails.dataset=='outdoor_temperature'))]
tails=tails.set_index(['scope','dataset','eps','method'],verify_integrity=True).sort_index()
rows=[['Source',r'$\epsilon$',r'\shortstack{Completed\\worst}',r'\shortstack{Repair\\worst}',r'\shortstack{Repair\\tail}',r'\shortstack{GLS\\tail}']]
for c in columns:
    rows.append(['SML2010' if c[1]=='indoor_co2' else 'Outdoor temp.',str(int(c[2])),
                 fmt(tails.loc[(*c,'our-completed'),'worst_block']),fmt(tails.loc[(*c,'our-fallback'),'worst_block'],True),
                 fmt(tails.loc[(*c,'our-fallback'),'tail10'],True),fmt(tails.loc[(*c,'GLS-fallback'),'tail10'])])
table('context_tail',['l']+['r']*5,rows)

style={'our-completed':('#5D7E91','D','-.'),'our-guarded':(hs.ORANGE,'^','--'),
       'our-fallback':(hs.OUR,'s','-'),'GLS-fallback':('#4D6A4F','o',':')}
fig,axes=hs.rowgrid(ncols=2,width=hs.DW,height=49,gap=19,bottom=9,legend_h=6)
handles=[Line2D([],[],color=c,marker=m,ls=ls,mfc=c if n=='our-fallback' else 'white',ms=2.5,lw=.85,label=labels[n]) for n,(c,m,ls) in style.items()]
hs.legend(fig,handles,4)
records=[]
for ax,(scope,ds) in zip(axes,[('regression','indoor_co2'),('temporal','outdoor_temperature')]):
    for n,(color,mark,line_) in style.items():
        yy=[float(pivot.loc[(scope,ds,e,n)]) for e in [1.,4.]]
        ax.plot([1,4],yy,color=color,marker=mark,ls=line_,mfc=color if n=='our-fallback' else 'white',ms=2.5,mew=.45,lw=.85)
        records.append(dict(figure='context_repair',scope=scope,dataset=ds,method=n,x=[1.,4.],y=yy,source='analysis/final_stage_means.csv'))
    ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);ax.set_ylim(bottom=0)
    hs.panel(ax,'(a) SML2010: regression' if ds=='indoor_co2' else '(b) Outdoor temperature: new times','NRMSE',r'Budget $\epsilon$')
hs.save(fig,'context_repair')

fig,axes=hs.rowgrid(ncols=2,width=hs.DW,height=47,gap=19,bottom=9,legend_h=6)
from matplotlib.patches import Patch
hs.legend(fig,[Patch(facecolor=hs.ORANGE,edgecolor=hs.INK,lw=.3,hatch='//',label='Original public context'),Patch(facecolor=hs.OUR,edgecolor=hs.INK,lw=.3,label='Repaired public context')],2)
for ax,(scope,ds) in zip(axes,[('regression','indoor_co2'),('temporal','outdoor_temperature')]):
    for off,metric,color,hatch in [(-.18,'old',hs.ORANGE,'//'),(.18,'new',hs.OUR,None)]:
        yy=[100*float(ss.loc[(scope,ds,e),metric]) for e in [1.,4.]]
        ax.bar(np.arange(2)+off,yy,width=.32,color=color,edgecolor=hs.INK,lw=.3,hatch=hatch)
        records.append(dict(figure='event_saturation',scope=scope,dataset=ds,method=metric,x=[1.,4.],y=yy,source='analysis/reencoded_saturation.csv'))
    ax.set_xticks([0,1],['1','4']);ax.set_ylim(0,105)
    hs.panel(ax,'(a) SML2010' if ds=='indoor_co2' else '(b) Outdoor temperature','Saturated active events (%)',r'Budget $\epsilon$')
hs.save(fig,'event_saturation')
(REP/'final_plotted_series.json').write_text(json.dumps(records,indent=2),encoding='utf8')
(REP/'final_figure_geometry.json').write_text(json.dumps(hs.RECORDS,indent=2),encoding='utf8')
print('Final context tables and figures exported from measured values.')
