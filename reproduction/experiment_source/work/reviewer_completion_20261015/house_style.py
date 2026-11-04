"""Re-render unchanged 002 result data using the adopted 001 visual contract.

Times New Roman, boxed axes/legends, exact IEEE column sizes, compact rows,
and the teal filled-square method identity match the 001 rendering source.
No fitting, selection, resampling, or new measurements occur in this script.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FixedLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/followup'; HOUR=ROOT/'data/confirmation'
FIG=ROOT/'assets/fusion'; QA=ROOT/'revision_records/style_alignment'
SCENES=['metro','beijing','occupancy']
NAMES={'metro':'Traffic','beijing':'AQ','occupancy':'CO₂'}
SW,DW=88.567871,181.353258
INK,GRID,OUR,GRAY,ORANGE='#202020','#B9B9B9','#246A83','#727272','#C78552'
STYLE={'original':(GRAY,'o',(0,(2.4,1.2))),'our':(OUR,'s','-')}
SERIES=[]; RECORDS=[]

def style():
    for name in ['times.ttf','timesbd.ttf','timesi.ttf']:
        path=Path('C:/Windows/Fonts')/name
        if path.exists():font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'font.size':7.0,
        'axes.labelsize':6.9,'axes.titlesize':7.2,'xtick.labelsize':6.3,'ytick.labelsize':6.3,
        'legend.fontsize':7.0,'legend.frameon':True,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','mathtext.fontset':'stix','axes.linewidth':.42,'lines.linewidth':.65,
        'axes.spines.top':True,'axes.spines.right':True,'xtick.major.size':1.6,'ytick.major.size':1.6,
        'xtick.major.width':.35,'ytick.major.width':.35,'axes.labelcolor':INK,'axes.edgecolor':INK,
        'text.color':INK,'xtick.color':INK,'ytick.color':INK,'axes.formatter.useoffset':False,
        'savefig.facecolor':'white','hatch.linewidth':.28,'xtick.direction':'out','ytick.direction':'out'})

def rowgrid(ncols=3,width=SW,height=32,legend_h=4.2,bottom=7.0,gap=7.3):
    fig=plt.figure(figsize=(width/25.4,height/25.4))
    top,left,right=height-legend_h-3.3,8.5,1.6
    ah=top-bottom;aw=(width-left-right-gap*(ncols-1))/ncols
    axes=[fig.add_axes([(left+j*(aw+gap))/width,bottom/height,aw/width,ah/height]) for j in range(ncols)]
    return fig,axes

def panel(ax,title,ylabel=None,xlabel=None):
    ax.text(.5,1.028,title,transform=ax.transAxes,ha='center',va='bottom',fontsize=7.2)
    ax.grid(axis='y',color=GRID,lw=.23,alpha=.55);ax.set_axisbelow(True);ax.tick_params(pad=.85)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    if ylabel:ax.set_ylabel(ylabel,labelpad=1.2)
    if xlabel:ax.set_xlabel(xlabel,labelpad=1.1)

def legend(fig,handles,ncol=2):
    lg=fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=ncol,
        frameon=True,fancybox=False,edgecolor=INK,facecolor='white',framealpha=1,
        handlelength=1.1,handletextpad=.22,columnspacing=.55,labelspacing=.12,borderpad=.23,
        borderaxespad=0,fontsize=7.0)
    lg.get_frame().set_linewidth(.35)

def line_handle(method,label):
    c,m,ls=STYLE[method]
    return Line2D([],[],color=c,marker=m,ls=ls,markerfacecolor=c if method=='our' else 'white',
        markeredgewidth=.45,ms=2.3,lw=.85 if method=='our' else .65,label=label)

def branch_legend(fig):legend(fig,[line_handle('original','Base'),line_handle('our','our')])

def trace(ax,x,y,method,figure,scene,source,condition):
    c,m,ls=STYLE[method]
    ax.plot(x,y,color=c,marker=m,ls=ls,markerfacecolor=c if method=='our' else 'white',
        mew=.45,ms=2.4 if method=='our' else 1.9,lw=.95 if method=='our' else .60,
        zorder=8 if method=='our' else 3,clip_on=False)
    SERIES.append(dict(figure=figure,scene=scene,method=method,condition=condition,
        x=list(map(float,x)),y=list(map(float,y)),source=source))

def save(fig,name):
    # Fixed canvas: tight bounding boxes would silently alter final font sizes.
    for ext in ['pdf','svg']:fig.savefig(FIG/f'{name}.{ext}')
    fig.savefig(FIG/f'{name}.png',dpi=600)
    fig.savefig(FIG/f'{name}_preview.png',dpi=240)
    RECORDS.append(dict(figure=name,width_mm=fig.get_figwidth()*25.4,
        height_mm=fig.get_figheight()*25.4,axis_count=len(fig.axes),
        axis_bounds=[list(ax.get_position().bounds) for ax in fig.axes]))
    plt.close(fig)

def figures():
    FIG.mkdir(parents=True,exist_ok=True);QA.mkdir(parents=True,exist_ok=True);style()
    gain=pd.read_csv(HOUR/'rmse_comparison.csv',float_precision='round_trip')
    tail=pd.read_csv(OUT/'tail/cell_risk.csv',float_precision='round_trip')
    fig,axs=rowgrid()
    legend(fig,[Patch(facecolor=OUR,edgecolor=INK,lw=.2,label='Episode NRMSE'),
        Patch(facecolor=ORANGE,edgecolor=INK,lw=.2,hatch='//',label='Pooled MSE')])
    for j,(ax,sc) in enumerate(zip(axs,SCENES)):
        g=gain[gain.scene==sc].sort_values('world');v=tail[tail.scene==sc].sort_values('world')
        assert list(g.world)==list(v.world)==list(range(6))
        x=np.arange(6)
        for delta,df,col,c,h,metric,src in [(-.17,g,'gain_pct',OUR,'','mean_episode_nrmse_reduction','data/confirmation/rmse_comparison.csv'),
            (.17,v,'pooled_mse_reduction_pct',ORANGE,'//','pooled_mse_reduction','data/followup/tail/cell_risk.csv')]:
            ax.bar(x+delta,df[col],width=.32,color=c,edgecolor=INK,lw=.2,hatch=h)
            SERIES.append(dict(figure='confirmation_risk',scene=sc,method=metric,x=list(map(float,x)),y=list(map(float,df[col])),source=src))
        ax.axhline(0,color=INK,lw=.42);ax.set_xticks(x,[str(i) for i in range(6)]);ax.set_xlim(-.6,5.6)
        panel(ax,NAMES[sc],'Reduction (%)' if j==0 else '', 'Condition')
    save(fig,'confirmation_risk')

    df=pd.read_csv(OUT/'analysis/paper_suite_means.csv',float_precision='round_trip')
    fig,axs=rowgrid(ncols=6,width=DW,height=35);branch_legend(fig)
    for j,(family,sc) in enumerate((f,s) for f in ['budget','participation'] for s in SCENES):
        ax=axs[j];part=df[(df.scene==sc)&(df.family==family)]
        if family=='participation':part=part[part.eps==4.]
        xcol='eps' if family=='budget' else 'rho'
        for method in ['original','our']:
            z=part[part.method==method].sort_values(xcol)
            trace(ax,z[xcol],z.rmse,method,'budget_participation',sc,'data/followup/analysis/paper_suite_means.csv',family)
        ticks=sorted(part[xcol].unique());ax.set_xticks(ticks,[f'{x:g}'.lstrip('0') for x in ticks]);ax.set_xlim(ticks[0],ticks[-1])
        panel(ax,NAMES[sc],'NRMSE' if j==0 else '', 'Budget ε' if family=='budget' else 'Participation ρ')
    save(fig,'budget_participation')

    df=pd.read_csv(OUT/'analysis/causal_prefix_means.csv',float_precision='round_trip')
    fig,axs=rowgrid();branch_legend(fig)
    for j,(ax,sc) in enumerate(zip(axs,SCENES)):
        for method in ['original','our']:
            z=df[(df.scene==sc)&(df.world==0)&(df.method==method)].sort_values('prefix')
            trace(ax,z.prefix,z.rmse,method,'causal_prefixes',sc,'data/followup/analysis/causal_prefix_means.csv','world=0')
        ax.set_xticks([1,2,4,8]);ax.set_xlim(1,8)
        panel(ax,NAMES[sc],'Latest NRMSE' if j==0 else '', 'Windows T')
    save(fig,'causal_prefixes')

    stab=pd.read_csv(OUT/'calibration/stability.csv',float_precision='round_trip')
    fig,axs=rowgrid();legend(fig,[line_handle('original','Earliest blocks'),line_handle('our','Latest blocks')])
    for j,(ax,sc) in enumerate(zip(axs,SCENES)):
        for side,method in [('first','original'),('last','our')]:
            z=stab[(stab.scene==sc)&(stab.eps==4)&(stab.side==side)].sort_values('blocks')
            trace(ax,z.blocks,z.weight,method,'calibration_stability',sc,'data/followup/calibration/stability.csv',side)
        ax.set_xticks([2,4,6,8]);ax.set_xlim(2,8);ax.set_ylim(0,1.03)
        panel(ax,NAMES[sc],'Weight' if j==0 else '', 'Public blocks')
        ax.yaxis.set_major_locator(FixedLocator([0,.5,1]))
    save(fig,'calibration_stability')

    df=pd.read_csv(OUT/'cost/isolated_summary.csv',float_precision='round_trip')
    fig,axs=rowgrid();legend(fig,[Patch(facecolor=GRAY,edgecolor=INK,lw=.2,label='Base'),
        Patch(facecolor=OUR,edgecolor=INK,lw=.2,hatch='//',label='Added auxiliary')])
    for j,(ax,sc) in enumerate(zip(axs,SCENES)):
        z=df[(df.scene==sc)&(df.panel=='anchor')];base=[];aux=[]
        for ep in [1.,4.]:
            zz=z[z.eps==ep].set_index('method');base.append(zz.loc['original','median_seconds']);aux.append(zz.loc['auxiliary','median_seconds'])
        ax.bar([0,1],base,.52,color=GRAY,edgecolor=INK,lw=.2)
        ax.bar([0,1],aux,.52,bottom=base,color=OUR,edgecolor=INK,lw=.2,hatch='//')
        ax.set_xticks([0,1],['1','4']);panel(ax,NAMES[sc],'Server time (s)' if j==0 else '', 'Budget ε')
        for method,values in [('original',base),('auxiliary',aux)]:
            SERIES.append(dict(figure='server_cost',scene=sc,method=method,x=[1.,4.],y=list(map(float,values)),source='data/followup/cost/isolated_summary.csv'))
    save(fig,'server_cost')
    (QA/'plotted_series.json').write_text(json.dumps(SERIES,indent=2),encoding='utf8')
    (QA/'figure_geometry.json').write_text(json.dumps(RECORDS,indent=2),encoding='utf8')
    print(f'Exported {len(RECORDS)} style-aligned figures; {len(SERIES)} measured series.')

if __name__=='__main__':figures()
