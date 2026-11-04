from core import *
import house_style as hs
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import shutil

REPORT=OUT/'report';TAB=REPORT/'tables';FIG=REPORT/'figures'
NAMES={'traffic_la':'LA traffic','air_italy':'Italy air','co2_room':'Room CO$_2$',
    'bike':'Bike counts','outdoor_temperature':'Outdoor temperature','indoor_co2':'SML2010 CO$_2$',
    'metro':'Traffic','beijing':'Air quality','occupancy':'CO$_2$'}
ORD={'external':['traffic_la','air_italy','co2_room'],'fresh':['bike','outdoor_temperature','indoor_co2'],'original':['metro','beijing','occupancy']}
LABEL={'our-002':'our (002)','our':'our (repaired)','GLS-refit':'GLS-reselected','GLS160':'GLS-160',
    'public':'Public forecast','public-bias':'Public+bias','PCKV-GRR+public-prior':'PCKV-GRR+prior',
    'repaired auxiliary':'Repaired auxiliary'}
STYLE={'our':(hs.OUR,'s','-'),'Base':(hs.GRAY,'o',(0,(2.4,1.2))),'our-002':(hs.ORANGE,'^','--')}

def data(phase,stem):
    folder=OUT/phase if phase!='fresh' else OUT/'fresh/external'
    return pd.read_csv(folder/f'analysis/{stem}.csv',float_precision='round_trip')

def table(name,columns,rows):
    txt='\\apptablebody{'+name+'}{\\begin{tabular}{|'+('|'.join(columns))+'|}\\hline\n'
    txt+='\n'.join(' & '.join(row)+'\\\\\\hline' for row in rows)+'\n\\end{tabular}}\n'
    (TAB/f'{name}.tex').write_text(txt,encoding='utf8')

def fmt(value,our=False,best=False,digits=4):
    z=f'{value:.{digits}f}'
    if best:z='\\textbf{'+z+'}'
    return '\\oursnum{'+z+'}' if our else z

def matrix(phase,metric,name,methods):
    df=data(phase,'cell_means');a=df.pivot(index='method',columns=['dataset','eps'],values=metric)
    cols=[(key,ep) for key in ORD[phase] for ep in [1.,4.]];minimum=a.loc[methods,cols].min()
    rows=[['Method']+['\\multicolumn{2}{c|}{'+NAMES[k]+'}' for k in ORD[phase]],['$\\epsilon$']+['1','4']*3]
    for method in methods:
        rows.append([LABEL.get(method,method)]+[fmt(a.loc[method,col],method=='our',abs(a.loc[method,col]-minimum[col])<1e-12) for col in cols])
    table(name,['l']+['r']*6,rows)

def handle(method):
    c,m,ls=STYLE[method];return Line2D([],[],color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',
        mew=.45,ms=2.4,lw=.95 if method=='our' else .65,label=LABEL.get(method,method))

def curves(phase):
    df=data(phase,'cell_means');fig,axes=hs.rowgrid(height=35)
    hs.legend(fig,[handle(k) for k in ['Base','our-002','our']],3)
    for j,(key,ax) in enumerate(zip(ORD[phase],axes)):
        for method in ['Base','our-002','our']:
            z=df[(df.dataset==key)&(df.method==method)].sort_values('eps');c,m,ls=STYLE[method]
            ax.plot(z.eps,z.rmse,color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',ms=2.4,mew=.45,lw=.9)
        ax.set_xticks([1,4]);ax.set_xlim(.8,4.2)
        title=NAMES[key].replace('Outdoor temperature','Outdoor temp.')
        hs.panel(ax,title,'NRMSE' if j==0 else '',r'Budget $\epsilon$')
    hs.save(fig,phase+'_repair')

def diagnostic():
    key='traffic_la_101_0_1_4.0';old=packet(OLD/f'external/target_results/{key}.npz');new=packet(OUT/f'external/target/{key}.npz')
    inp=packet(OLD/f'external/target_packets/{key}.npz');dd=packet(OLD/'external/data/traffic_la.npz');std=float(dd['std'][0]);mean=float(dd['mean'][0])
    lo,hi,_,_=envelope(inp);x=np.arange(64);fig,ax=hs.rowgrid(ncols=2,width=hs.DW,height=51,gap=18,legend_h=5,bottom=9)
    truth=old['truth'].ravel()*std+mean
    handles=[Line2D([],[],color=hs.INK,lw=.75,label='Reference')]+[handle(n) for n in ['Base','our-002','our']]
    hs.legend(fig,handles,4)
    series=[]
    for i,part in enumerate([slice(None),slice(32,40)]):
        xx=x[part] if i==0 else np.arange(1,9)
        if i==1:ax[i].fill_between(xx,lo.ravel()[part]*std+mean,hi.ravel()[part]*std+mean,color=hs.OUR,alpha=.13,lw=0)
        ax[i].plot(xx,truth[part],color=hs.INK,lw=.8,label='Reference')
        for method in ['Base','our-002','our']:
            if i==1 and method=='our-002':continue
            v=old['our'] if method=='our-002' else old['Base'] if method=='Base' else new['our']
            v=v.ravel()*std+mean;c,m,ls=STYLE[method]
            ax[i].plot(xx,v[part],color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',markevery=4 if i==0 else 1,ms=2.3,mew=.45,lw=.8)
            series.append(dict(panel=i,method=method,x=xx.tolist(),y=v[part].tolist()))
        hs.panel(ax[i],'(a) Full episode, full range' if i==0 else '(b) Repaired fifth window','Vehicles / 5 min','Query index')
    hs.save(fig,'failure_repair');save(OUT/'diagnostic_plot_values.json',series)

def original():
    df=data('original','cell_means');rows=[['Scene','Condition','Base','our (002)','our (repair)','Gain (\\%)']]
    wn=['Reference','$N=512$','$N=4096$','$\\epsilon=1$','$\\rho=.2$','$\\alpha=.05$']
    fig,axes=hs.rowgrid(ncols=3,width=hs.DW,height=39,gap=13,bottom=9)
    hs.legend(fig,[handle(n) for n in ['our-002','our']],2)
    for j,(key,ax) in enumerate(zip(ORD['original'],axes)):
        a=df[df.dataset==key].pivot(index='condition',columns='method',values='rmse').sort_index()
        for method in ['our-002','our']:
            c,m,ls=STYLE[method];g=100*(1-a[method]/a['Base']);ax.plot(a.index,g,color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',ms=2.4,mew=.45)
        ax.axhline(0,color=hs.INK,lw=.4);ax.set_xticks(range(6));ax.set_xlim(-.2,5.2)
        hs.panel(ax,NAMES[key],'Reduction vs Base (%)' if j==0 else '', 'Condition index')
        for condition,z in a.iterrows():rows.append([NAMES[key],wn[int(condition)],fmt(z['Base']),fmt(z['our-002']),fmt(z['our'],True),f'{100*(1-z["our"]/z["Base"]):.2f}'])
    hs.save(fig,'original_retention');table('original_main',['l','l','r','r','r','r'],rows)
    full=data('original','full_main_literature_means')
    # All original named-paper baselines remain in a complete companion table.
    for key in ORD['original']:
        part=full[full.dataset==key].pivot(index='method',columns='condition',values='rmse')
        if part.index.duplicated().any():raise AssertionError('Duplicate method rows')
        rows=[['Method']+wn]
        for method,z in part.iterrows():
            label=LABEL.get(method,method).replace('_','\\_').replace('+','+\\allowbreak ')
            rows.append([label]+[fmt(v,method=='our') for v in z])
        table('literature_'+key,['>{\\raggedright\\arraybackslash}p{84pt}']+['r']*6,rows)

def summaries():
    for phase in ['external','fresh']:
        refs=['public','public-bias','TIME-DMF','TTDI','PCKV-GRR+public-prior','Scalar-D10','Scalar-D6','GLS160','GLS-refined','GLS-refit','Base','our-002','our']
        matrix(phase,'rmse',phase+'_main',refs)
        matrix(phase,'mse',phase+'_mse',['Base','our-002','Postclip-only','Anchor-only','Envelope-only','our'])
        matrix(phase,'rmse',phase+'_ablation',['Numerics-only','Base+envelope','Postclip-only','Anchor-only','Envelope-only','Frozen-weight','repaired auxiliary','k2','our','k8'])
        curves(phase)
    rows=[['Evidence','vs','Gain (\\%)','Lower','Upper']]
    for phase in ['original','external','fresh']:
        df=data(phase,'macro_intervals');df=df[(df.block_length==4)&(df.metric=='rmse')]
        for ref in ['Base','our-002','Postclip-only']:
            z=df[df.reference==ref].iloc[0];rows.append([phase,LABEL.get(ref,ref),f'{z.point_pct:+.2f}',f'{z.lower_pct:+.2f}',f'{z.upper_pct:+.2f}'])
    table('uncertainty',['l','l','r','r','r'],rows)
    rows=[['Source','$\\epsilon$','Covered (\\%)','Old outside','New outside']]
    for phase in ['external','fresh']:
        for z in data(phase,'coverage_summary').itertuples():rows.append([NAMES[z.dataset],str(int(z.eps)),f'{z.coverage_pct:.2f}',str(z.old_outside),str(z.new_outside)])
    table('coverage',['l','c','r','r','r'],rows)
    rows=[['Source','$\\epsilon$','Base','our (002)','our (repair)']]
    for phase in ['external','fresh']:
        t=data(phase,'tails');t=t.pivot(index=['dataset','eps'],columns='method',values='worst_episode')
        for (key,ep),z in t.iterrows():rows.append([NAMES[key],str(int(ep)),fmt(z['Base']),fmt(z['our-002']),fmt(z['our'],True)])
    table('tails',['l','c','r','r','r'],rows)

def run():
    TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
    shutil.copytree(OLD/'report/styles',REPORT/'styles',dirs_exist_ok=True)
    hs.style();hs.FIG=FIG
    diagnostic();original()
    if (OUT/'fresh/external/analysis/cell_means.csv').exists():summaries()
    else:
        curves('external')
        matrix('external','rmse','external_main',['TIME-DMF','TTDI','Scalar-D10','Scalar-D6','GLS-refit','Base','our-002','our'])
    save(OUT/'figure_manifest.json',dict(contract=read(Path(__file__).with_name('figure_contract.json')),figures=hs.RECORDS))
    print('FIGURES AND TABLES GENERATED',flush=True)

if __name__=='__main__':run()
