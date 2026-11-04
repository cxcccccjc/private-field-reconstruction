from pathlib import Path
import sys,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
OUT=Path(__file__).resolve().parent
FONT=Path('C:/Windows/Fonts/times.ttf')
if FONT.exists():fm.fontManager.addfont(str(FONT))
plt.rcParams.update({'font.family':'Times New Roman','font.size':7,'axes.labelsize':7,
 'xtick.labelsize':6.7,'ytick.labelsize':6.7,'legend.fontsize':7,'axes.linewidth':.42,
 'axes.spines.top':True,'axes.spines.right':True,'legend.frameon':True,
 'legend.fancybox':False,'legend.edgecolor':'#202020','legend.facecolor':'white',
 'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
rows=list(csv.DictReader((OUT/'geometry_information.csv').open(encoding='utf-8')))
fig,ax=plt.subplots(figsize=(88.567871/25.4,49.5/25.4))
for r,c,m,ls in [(1,'#508BC1','o','-'),(2,'#D89A64','s','--'),(4,'#61A797','^','-.'),(7,'#73549B','D',':')]:
    pts=[]
    for ep in [.5,1,2,4]:
        a=next(x for x in rows if float(x['eps'])==ep and int(x['nodal_rank'])==r and x['method']=='complement_D10')
        b=next(x for x in rows if float(x['eps'])==ep and int(x['nodal_rank'])==r and x['method']=='direct_D16')
        pts.append(float(a['root_bound'])/float(b['root_bound']))
    ax.plot([.5,1,2,4],pts,color=c,marker=m,linestyle=ls,lw=.7,ms=2.6,mfc='white',mew=.45,label=f'Rank {r}')
ax.axhline(1,color='0.3',lw=.75,ls='--')
ax.set(xlabel=r'Event budget $\epsilon$',ylabel='Root-bound ratio (D10 / D16)',xticks=[.5,1,2,4],xlim=(.4,4.1),ylim=(.48,4.5))
ax.set_yticks([.5,1,2,3,4]);ax.grid(axis='y',color='0.88',lw=.4)
legend=fig.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5725,1.005),columnspacing=.6,handlelength=1.3,fontsize=7)
legend.get_frame().set_linewidth(.42)
fig.subplots_adjust(left=.165,right=.98,bottom=.22,top=.84)
for ext in ['pdf','svg','png']:fig.savefig(OUT/f'geometry_information.{ext}',dpi=600)
plt.close(fig)
print('Exported unchanged conditional-information ratios in the manuscript P4 house style.')
