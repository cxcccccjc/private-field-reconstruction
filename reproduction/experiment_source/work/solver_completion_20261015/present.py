"""Tables and figures from measured results, retaining the adopted house style."""
from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/solver_completion_20261015';REP=OUT/'report';TAB=REP/'tables';FIG=REP/'figures'
sys.path.insert(0,str(ROOT/'work/reviewer_completion_20261015'))
import house_style as hs
import numpy as np,pandas as pd
from matplotlib.lines import Line2D
NAMES={'beijing':'Air quality','metro':'Traffic','occupancy':'CO$_2$','air_italy':'Italy air','traffic_la':'LA traffic','co2_room':'Room CO$_2$','bike':'Bike counts','outdoor_temperature':'Outdoor temp.','indoor_co2':'SML2010 CO$_2$'}
ORDER={'original':['beijing','metro','occupancy'],'external':['air_italy','traffic_la','co2_room'],'fresh':['bike','outdoor_temperature','indoor_co2']}
LABEL={'our-guarded':'our (guarded)','our-completed':'our (completed)','our-reselected':'our (reselected)','our-anchor':'our (anchor)','our-002':'our (002)','PCKV-GRR+public-prior':'PCKV-GRR+prior','public':'Public forecast'}
STYLE={'our-guarded':(hs.OUR,'s','-'),'our-completed':('#5D7E91','D','-.'),'our-anchor':(hs.ORANGE,'^','--'),'Base':(hs.GRAY,'o',(0,(2.4,1.2))),'GLS':('#4D6A4F','D',':'),'our-reselected':('#6D5475','v','-.')}
SERIES=[]
def csv(name):return pd.read_csv(OUT/'analysis'/name,float_precision='round_trip')
def name(x):return LABEL.get(x,x)
def table(stem,cols,rows):
    (TAB/f'{stem}.tex').write_text('\\apptablebody{'+stem+'}{\\begin{tabular}{|'+('|'.join(cols))+'|}\\hline\n'+'\n'.join(' & '.join(row)+'\\\\\\hline' for row in rows)+'\n\\end{tabular}}\n',encoding='utf8')
def fmt(x,ours=False,best=False,digits=4):
    v=f'{x:.{digits}f}'
    if best:v='\\textbf{'+v+'}'
    return '\\oursnum{'+v+'}' if ours else v
def handle(m):
    col,mark,ls=STYLE[m]
    return Line2D([],[],color=col,marker=mark,ls=ls,mfc=col if m=='our-guarded' else 'white',mew=.45,ms=2.4,lw=.8,label=name(m))
def line(ax,x,y,m,fig,panel):
    col,mark,ls=STYLE[m];ax.plot(x,y,color=col,marker=mark,ls=ls,mfc=col if m=='our-guarded' else 'white',mew=.45,ms=2.4,lw=.8,markevery=4 if len(x)>20 else 1)
    SERIES.append(dict(figure=fig,panel=panel,method=m,x=list(map(float,x)),y=list(map(float,y))))

def matrices():
    df=csv('endpoint_comparison.csv')
    gm=csv('guard_regression_means.csv');df=pd.concat([df,gm[(gm.method=='our-guarded')&(gm.phase=='fresh')]],ignore_index=True)
    for phase,sets in ORDER.items():
        part=df[df.phase==phase];a=part.pivot(index='method',columns=['dataset','eps'],values='rmse')
        methods=['Public forecast','Public persistence','Base','our-002','our-anchor','our-completed','our-reselected','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+public-prior']
        if phase=='original':methods.append('PCKV-GRR+public-prior (7 cells)')
        if phase=='fresh':methods.insert(methods.index('our-completed')+1,'our-guarded')
        methods=[m for m in methods if m in a.index];cols=[(k,e) for k in sets for e in [1.,4.]]
        rows=[['Method']+['\\multicolumn{2}{c|}{'+NAMES[k]+'}' for k in sets],['$\\epsilon$']+['1','4']*3]
        mi=a.loc[methods,cols].min()
        for m in methods:rows.append([name(m).replace('PCKV-GRR+public-prior (7 cells)','PCKV-GRR+prior (7)')]+[fmt(a.loc[m,c],m==('our-guarded' if phase=='fresh' else 'our-completed'),abs(a.loc[m,c]-mi[c])<1e-12) for c in cols])
        table(phase+'_endpoints',['l']+['r']*6,rows)
    allc=csv('cell_summary_all.csv');rows=[['Scene','Condition','002','Anchor','Completed','$\\Delta_{002}$ (\\%)']]
    for key in ORDER['original']:
        p=allc[(allc.phase=='original')&(allc.dataset==key)].pivot(index='condition',columns='method',values='rmse')
        for co,lab in [('Base','Default'),('N512','$N=512$'),('N4096','$N=4096$'),('epsilon1','$\\epsilon=1$'),('rho0.2','$\\rho=.2$'),('alpha0.05','$\\alpha=.05$')]:
            z=p.loc[co];change=100*(z['our-completed']/z['our-002']-1)
            rows.append([NAMES[key],lab,fmt(z['our-002']),fmt(z['our-anchor']),fmt(z['our-completed'],True),f'{change:+.2f}'])
    table('original_regression',['l','l','r','r','r','r'],rows)
    tail=csv('tail_risk.csv');rows=[['Source','$\\epsilon$','Anchor worst','New worst','New tail','GLS tail']]
    for ph in ['external','fresh']:
        for key in ORDER[ph]:
            for ep in [1.,4.]:
                a=tail[(tail.dataset==key)&(tail.eps==ep)].set_index('method')
                rows.append([NAMES[key],str(int(ep)),fmt(a.loc['our-anchor','worst']),fmt(a.loc['our-completed','worst'],True),fmt(a.loc['our-completed','top10'],True),fmt(a.loc['GLS','top10'])])
    table('tail_risk',['l']+['r']*5,rows)
    pol=csv('frozen_policies.csv');rows=[['Source','$\\epsilon$','Retained / reselected family',r'$w_{\rm P}$',r'$w_{\rm R}$']]
    short={'L1-Trend-D10':'trend','candidate_NLL':'structured NLL','candidate':'structured GLS','previous_GLS':'curvature GLS','previous_NLL':'curvature NLL','Scalar-D10':'scalar','GLS':'GLS'}
    for key in sum(ORDER.values(),[]):
        for ep in [1.,4.]:
            d=pol[(pol.dataset==key)&(pol.eps==ep)].set_index('variant');a,b=d.loc['primary'],d.loc['reselected']
            rows.append([NAMES[key],str(int(ep)),short[a.partner]+' / '+short[b.partner],fmt(a.weight,False,False,3),fmt(b.weight,False,False,3)])
    table('policies',['l','r','l','r','r'],rows)
    pv=csv('public_forward_validation.csv');rows=[['Source','$\\epsilon$','Held-out Base','Forward-selected','Change (\\%)']]
    for _,z in pv.iterrows():rows.append([NAMES[z.dataset],str(int(z.eps)),fmt(z.held_base),fmt(z.held_nrmse),f'{100*(1-z.held_nrmse/z.held_base):+.2f}'])
    table('public_forward',['l','r','r','r','r'],rows)
    a=csv('same_report_author_means.csv').pivot(index='method',columns=['dataset','eps'],values='rmse')
    cols=[(k,e) for k in ORDER['original'] for e in [1.,4.]]
    methods=['Base','our-anchor','our-completed','our-reselected','GLS','Scalar-D10','TIME-DMF','TTDI'];mi=a.loc[methods,cols].min()
    rows=[['Method']+['\\multicolumn{2}{c|}{'+NAMES[k]+'}' for k in ORDER['original']],['$\\epsilon$']+['1','4']*3]
    for m in methods:rows.append([name(m)]+[fmt(a.loc[m,c],m=='our-completed',abs(a.loc[m,c]-mi[c])<1e-12) for c in cols])
    table('same_report_authors',['l']+['r']*6,rows)
    g=csv('guard_regression_cases.csv');orig=csv('all_metrics.csv');gg=pd.concat([g,orig])
    gg=gg[gg.dataset=='indoor_co2'];mu=gg.groupby(['method','eps']).rmse.mean();mx=gg.groupby(['method','eps']).rmse.max()
    rows=[['Method','Mean, $1$','Mean, $4$','Worst, $1$','Worst, $4$']]
    for m in ['our-anchor','our-completed','our-guarded','GLS','Guard-to-persistence']:
        rows.append([name(m)]+[fmt(a.loc[m,e],m=='our-guarded') for a in [mu,mx] for e in [1.,4.]])
    table('guard',['l']+['r']*4,rows)

def figures():
    df=csv('guard_regression_means.csv')
    df=df[(df.phase!='original')|df.condition.isin(['Base','epsilon1'])]
    for phase in ['external','fresh']:
        fig,axes=hs.rowgrid(ncols=3,width=hs.DW,height=45,gap=14,bottom=9,legend_h=6)
        methods=['Base','our-anchor','our-guarded','GLS'];hs.legend(fig,[handle(m) for m in methods],4)
        for ax,key in zip(axes,ORDER[phase]):
            for m in methods:
                z=df[(df.dataset==key)&(df.method==m)].sort_values('eps');line(ax,z.eps,z.rmse,m,phase+'_endpoints',key)
            ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);hs.panel(ax,NAMES[key],'NRMSE','Budget $\\epsilon$')
        hs.save(fig,phase+'_endpoints')
    src=OUT/'fresh/target/indoor_co2_101_0_5_1.0.npz'
    with np.load(src,allow_pickle=False) as p:z={k:p[k] for k in p.files}
    with np.load(OUT/'guard/fresh/indoor_co2_101_0_5_1.0.npz',allow_pickle=False) as p:z['our-guarded']=p['our-guarded']
    with np.load(ROOT/'outputs/constraint_repair_20261015/fresh/external/data/indoor_co2.npz',allow_pickle=False) as p:std=float(p['std'][0]);mean=float(p['mean'][0])
    fig,axes=hs.rowgrid(ncols=2,width=hs.DW,height=55,gap=19,bottom=9,legend_h=6)
    hs.legend(fig,[Line2D([],[],color=hs.INK,lw=.8,label='Reference')]+[handle(m) for m in ['our-anchor','our-completed','our-guarded','GLS']],5)
    for j,ax in enumerate(axes):
        x=np.arange(1,65);y=z['truth'].ravel()*std+mean;ax.plot(x,y,color=hs.INK,lw=.7)
        SERIES.append(dict(figure='sml_case',panel=j,method='Reference',x=x.tolist(),y=y.tolist()))
        for m in ['our-anchor','our-completed','our-guarded','GLS']:
            if j==1 and m=='our-anchor':continue
            line(ax,x,z[m].ravel()*std+mean,m,'sml_case',j)
        hs.panel(ax,'(a) Full range' if j==0 else '(b) Completed reconstruction','CO$_2$ (ppm)','Query index')
    hs.save(fig,'sml_case')

def holdout():
    if not (OUT/'analysis/holdout_cell_summary.csv').exists():return
    df=csv('holdout_cell_summary.csv');gm=csv('guard_holdout_means.csv');df=pd.concat([df,gm[gm.method.isin(['our-guarded','Guard-to-persistence'])]],ignore_index=True)
    sets=['traffic_la','bike','outdoor_temperature'];a=df.pivot(index='method',columns=['dataset','eps'],values='rmse');cols=[(k,e) for k in sets for e in [1.,4.]]
    methods=['public','Public persistence','Base','our-anchor','our-completed','our-guarded','our-reselected','Guard-to-persistence','GLS','Scalar-D10','TIME-DMF','TTDI','PCKV-GRR+public-prior']
    rows=[['Method']+['\\multicolumn{2}{c|}{'+NAMES[k]+'}' for k in sets],['$\\epsilon$']+['1','4']*3];mi=a.loc[methods,cols].min()
    for m in methods:rows.append([name(m)]+[fmt(a.loc[m,c],m=='our-guarded',abs(a.loc[m,c]-mi[c])<1e-12) for c in cols])
    table('holdout',['l']+['r']*6,rows)
    comp=csv('holdout_paired.csv');rows=[['Source','$\\epsilon$','Vs Base (\\%)','Vs GLS (\\%)','Vs Scalar (\\%)']]
    for key in sets:
        for ep in [1.,4.]:
            p=comp[(comp.dataset==key)&(comp.eps==ep)&(comp.method=='our-completed')].set_index('reference')
            rows.append([NAMES[key],str(int(ep))]+[f'{p.loc[m,"improvement_pct"]:+.2f}' for m in ['Base','GLS','Scalar-D10']])
    table('holdout_gain',['l']+['r']*4,rows)

if __name__=='__main__':
    for path in [REP,TAB,FIG,REP/'styles']:path.mkdir(parents=True,exist_ok=True)
    old=ROOT/'outputs/constraint_repair_20261015/anchor_revision/report'
    for path in (old/'styles').glob('*'):shutil.copy2(path,REP/'styles'/path.name)
    shutil.copy2(ROOT/'outputs/current_manuscript/IEEEtran.cls',REP/'IEEEtran.cls')
    hs.FIG=FIG;hs.style();matrices();figures();holdout()
    (REP/'plotted_series.json').write_text(json.dumps(SERIES,ensure_ascii=False,indent=2),encoding='utf8')
    (REP/'figure_geometry.json').write_text(json.dumps(hs.RECORDS,indent=2),encoding='utf8')
    print('Generated',len(hs.RECORDS),'figures and',len(list(TAB.glob('*.tex'))),'tables')
