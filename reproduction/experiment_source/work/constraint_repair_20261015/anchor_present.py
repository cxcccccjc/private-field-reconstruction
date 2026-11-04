"""Publication figures/tables for the selected correction; no model fitting.

Portable copy lives in anchor_revision/reproduce and uses only included data.
"""
from pathlib import Path
import sys,json,shutil
import numpy as np,pandas as pd
if (Path(__file__).parent/'house_style.py').exists():
    ROOT=Path(__file__).resolve().parents[1]
else:
    ROOT=Path(__file__).resolve().parents[2]/'outputs/constraint_repair_20261015/anchor_revision'
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reviewer_completion_20261015'))
import house_style as hs
from matplotlib.lines import Line2D

REPORT=ROOT/'report';TAB=REPORT/'tables';FIG=REPORT/'figures'
NAMES={'traffic_la':'LA traffic','air_italy':'Italy air','co2_room':'Room CO$_2$',
    'bike':'Bike counts','outdoor_temperature':'Outdoor temperature','indoor_co2':'SML2010 CO$_2$',
    'metro':'Traffic','beijing':'Air quality','occupancy':'CO$_2$'}
ORDER={'external':['traffic_la','air_italy','co2_room'],'fresh':['bike','outdoor_temperature','indoor_co2'],
    'original':['metro','beijing','occupancy']}
LABEL={'our-002':'our (002)','our':'our (repaired)','GLS-refit':'GLS-reselected','GLS160':'GLS-160',
    'public':'Public forecast','public-bias':'Public+bias','PCKV-GRR+public-prior':'PCKV-GRR+prior',
    'Fixed-range':'Fixed-range trial'}
STYLE={'our':(hs.OUR,'s','-'),'Base':(hs.GRAY,'o',(0,(2.4,1.2))),'our-002':(hs.ORANGE,'^','--'),
    'Fixed-range':('#788C79','D',':')}
SERIES=[]

def data(phase,stem):return pd.read_csv(ROOT/phase/f'analysis/{stem}.csv',float_precision='round_trip')
def read(path):return json.loads(Path(path).read_text('utf8'))
def packet(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def table(name,cols,rows):
    text='\\apptablebody{'+name+'}{\\begin{tabular}{|'+('|'.join(cols))+'|}\\hline\n'
    text+='\n'.join(' & '.join(row)+'\\\\\\hline' for row in rows)+'\n\\end{tabular}}\n'
    (TAB/f'{name}.tex').write_text(text,encoding='utf8')
def fmt(value,ours=False,best=False,digits=4):
    x=f'{value:.{digits}f}'
    if best:x='\\textbf{'+x+'}'
    return '\\oursnum{'+x+'}' if ours else x
def handle(method):
    c,m,ls=STYLE[method]
    return Line2D([],[],color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',
        mew=.45,ms=2.4,lw=.95 if method=='our' else .65,label=LABEL.get(method,method))
def plot(ax,x,y,method,figure,panel):
    c,m,ls=STYLE[method]
    ax.plot(x,y,color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',ms=2.4,mew=.45,lw=.9,
        markevery=4 if len(x)>20 else 1)
    SERIES.append(dict(figure=figure,panel=panel,method=method,x=list(map(float,x)),y=list(map(float,y))))

def diagnostic():
    z=packet(ROOT/'diagnostic_case.npz');std=float(z['std'][0]);mean=float(z['mean'][0]);xx=np.arange(64)
    fig,axes=hs.rowgrid(ncols=2,width=hs.DW,height=51,gap=18,legend_h=5,bottom=9)
    hs.legend(fig,[Line2D([],[],color=hs.INK,lw=.75,label='Reference')]+[handle(m) for m in ['Base','our-002','our']],4)
    for j,part in enumerate([slice(None),slice(32,40)]):
        x=xx[part] if j==0 else np.arange(1,9);y=z['truth'].ravel()[part]*std+mean
        axes[j].plot(x,y,color=hs.INK,lw=.8)
        SERIES.append(dict(figure='failure_repair',panel=j,method='Reference',x=x.tolist(),y=y.tolist()))
        for m in ['Base','our-002','our']:
            if j==1 and m=='our-002':continue
            v=z['old' if m=='our-002' else m].ravel()[part]*std+mean
            plot(axes[j],x,v,m,'failure_repair',j)
        hs.panel(axes[j],'(a) Full episode, full range' if j==0 else '(b) Repaired fifth window','Vehicles / 5 min','Query index')
    hs.save(fig,'failure_repair')

def rays():
    df=pd.read_csv(ROOT/'affine_ray.csv');fig,axes=hs.rowgrid(ncols=2,width=hs.SW,height=41,gap=12,bottom=9)
    hs.legend(fig,[handle(m) for m in ['our-002','our']],2)
    for j,(dr,ax) in enumerate(zip(['level','slope'],axes)):
        d=df[df.direction==dr]
        for m,col in [('our-002','old_objective'),('our','repaired_objective')]:
            plot(ax,d.amplitude,d[col]-float(d[col].iloc[0]),m,'affine_penalty',dr)
        ax.set_xticks([0,256,512]);ax.axhline(0,color=hs.INK,lw=.4)
        hs.panel(ax,'(a) Common level' if j==0 else '(b) Linear slope','Objective change' if j==0 else '', 'Added amplitude')
    hs.save(fig,'affine_penalty')

def matrix(phase,metric,name,methods):
    a=data(phase,'cell_means').pivot(index='method',columns=['dataset','eps'],values=metric)
    cols=[(k,e) for k in ORDER[phase] for e in [1.,4.]];minimum=a.loc[methods,cols].min()
    headers=[NAMES[k].replace('Outdoor temperature','Outdoor temp.') for k in ORDER[phase]]
    rows=[['Method']+['\\multicolumn{2}{c|}{'+k+'}' for k in headers],['$\\epsilon$']+['1','4']*3]
    for m in methods:rows.append([LABEL.get(m,m)]+[fmt(a.loc[m,c],m=='our',abs(a.loc[m,c]-minimum[c])<1e-12) for c in cols])
    table(name,['l']+['r']*6,rows)

def curves(phase):
    df=data(phase,'cell_means');fig,axes=hs.rowgrid(height=35)
    methods=['Base','our-002','our'] if phase=='external' else ['Base','Fixed-range','our']
    hs.legend(fig,[handle(m) for m in methods],3)
    for j,(key,ax) in enumerate(zip(ORDER[phase],axes)):
        for m in methods:
            z=df[(df.dataset==key)&(df.method==m)].sort_values('eps');plot(ax,z.eps,z.rmse,m,phase+'_repair',key)
        ax.set_xticks([1,4]);ax.set_xlim(.8,4.2)
        hs.panel(ax,NAMES[key].replace('Outdoor temperature','Outdoor temp.'),'NRMSE' if j==0 else '',r'Budget $\epsilon$')
    hs.save(fig,phase+'_repair')

def original():
    df=data('original','cell_means');rows=[['Scene','Condition','Base','our (002)','our (repair)','Gain (\\%)']]
    names=['Reference','$N=512$','$N=4096$','$\\epsilon=1$','$\\rho=.2$','$\\alpha=.05$']
    fig,axes=hs.rowgrid(ncols=3,width=hs.DW,height=39,gap=13,bottom=9)
    hs.legend(fig,[handle(n) for n in ['our-002','our']],2)
    for j,(key,ax) in enumerate(zip(ORDER['original'],axes)):
        a=df[df.dataset==key].pivot(index='condition',columns='method',values='rmse').sort_index()
        for m in ['our-002','our']:plot(ax,a.index,100*(1-a[m]/a['Base']),m,'original_retention',key)
        ax.axhline(0,color=hs.INK,lw=.4);ax.set_xticks(range(6));ax.set_xlim(-.2,5.2)
        hs.panel(ax,NAMES[key],'Reduction vs Base (%)' if j==0 else '', 'Condition index')
        for co,z in a.iterrows():rows.append([NAMES[key],names[int(co)],fmt(z.Base),fmt(z['our-002']),fmt(z['our'],True),f'{100*(1-z["our"]/z.Base):.2f}'])
    hs.save(fig,'original_retention');table('original_main',['l','l','r','r','r','r'],rows)
    full=data('original','full_main_literature_means')
    for key in ORDER['original']:
        part=full[full.dataset==key].pivot(index='method',columns='condition',values='rmse')
        rows=[['Method']+names]
        for m,z in part.iterrows():
            name=LABEL.get(m,m).replace('_','\\_').replace('+','+\\allowbreak ')
            rows.append([name]+[fmt(v,m=='our') for v in z])
        table('literature_'+key,['>{\\raggedright\\arraybackslash}p{84pt}']+['r']*6,rows)

def summaries():
    methods=['public','public-bias','TIME-DMF','TTDI','PCKV-GRR+public-prior','Scalar-D10','Scalar-D6','GLS160','GLS-refined','GLS-refit','Base','our-002','our']
    for phase in ['external','fresh']:
        matrix(phase,'rmse',phase+'_main',methods)
        matrix(phase,'rmse',phase+'_mechanism',['our-002','Numerics-only','Postclip-only','Envelope-only','Fixed-range','our'])
        matrix(phase,'mse',phase+'_mse',['Base','our-002','Fixed-range','our'])
        curves(phase)
    rows=[['Source','$\\epsilon$','Base','our (002)','our (repair)']]
    for phase in ['external','fresh']:
        a=data(phase,'tails').pivot(index=['dataset','eps'],columns='method',values='worst_episode')
        for (key,ep),z in a.iterrows():rows.append([NAMES[key],str(int(ep)),fmt(z.Base),fmt(z['our-002']),fmt(z['our'],True)])
    table('tails',['l','c','r','r','r'],rows)
    rows=[['Evidence','Cases','vs Base (\\%)','vs our (002) (\\%)']]
    for ph,count in [('original',1800),('external',480),('fresh',464)]:
        z=data(ph,'macro_intervals').query('metric=="rmse" and block_length==4').set_index('reference')
        old_gain=z.loc['our-002','point_pct'];old_text='$\\approx0$' if abs(old_gain)<1e-4 else f'{old_gain:+.4f}'
        rows.append([{'original':'Original','external':'Exposed external','fresh':'New sources'}[ph],str(count),f'{z.loc["Base","point_pct"]:+.4f}',old_text])
    table('aggregate',['l','r','r','r'],rows)
    df=pd.read_csv(ROOT/'timing_summary.csv');a=df.pivot(index=['dataset','eps'],columns='method',values='median_seconds')
    rows=[['Source','$\\epsilon$','Old auxiliary (s)','Repaired auxiliary (s)']]
    for (key,ep),z in a.iterrows():rows.append([NAMES[key],str(int(ep)),fmt(z.old_auxiliary),fmt(z.selected_auxiliary,True)])
    table('timing',['l','c','r','r'],rows)
    dg=read(ROOT/'diagnostic.json');rows=[['Prediction','Episode NRMSE','Physical RMSE']]
    for m in ['Base','old_auxiliary','our-002','auxiliary','our']:
        name={'old_auxiliary':'Old auxiliary','auxiliary':'Repaired auxiliary'}.get(m,LABEL.get(m,m));v=dg['metrics'][m]
        rows.append([name,fmt(v['rmse'],m=='our',digits=6),fmt(v['physical_rmse'],m=='our',digits=4)])
    table('diagnostic',['l','r','r'],rows)

def run():
    TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);hs.style();hs.FIG=FIG
    diagnostic();rays();original();summaries()
    (ROOT/'plotted_values.json').write_text(json.dumps(SERIES,indent=2),encoding='utf8')
    (ROOT/'figure_geometry.json').write_text(json.dumps(hs.RECORDS,indent=2),encoding='utf8')
    print('SELECTED CORRECTION FIGURES/TABLES COMPLETE',len(hs.RECORDS))

if __name__=='__main__':run()
