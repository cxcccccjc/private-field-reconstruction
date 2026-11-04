"""Generate publication assets from completed results using the adopted style."""
from supplement_runtime import *
import house_style as hs
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import argparse

REPORT=OUT/'report';TABLES=REPORT/'tables';FIG=REPORT/'figures'
ORDER=['traffic_la','air_italy','co2_room'];OLD=['metro','beijing','occupancy']
NAMES={'traffic_la':'Traffic (LA)','air_italy':'AQ (Italy)','co2_room':'CO$_2$ (room)',
    'metro':'Traffic','beijing':'AQ','occupancy':'CO$_2$'}
STYLE={'our':('#246A83','s','-'),'Base':('#727272','o',(0,(2.4,1.2))),
    'auxiliary':('#8778A1','^',(0,(1,1.2))),'public':('#C78552','D',(0,(3,1,1,1))),
    'GLS160':('#C78552','^','--'),'GLS-refined':('#52836C','D',':'),
    'GLS-refit':('#52836C','D',(0,(3,1,1,1))),
    'Scalar-D10':('#C78552','v','--'),'Scalar-D6':('#8778A1','^',':')}
LABEL={'our':'our','Base':'Base','auxiliary':'Auxiliary','public':'Public',
    'GLS160':'GLS-160','GLS-refined':'GLS-refined','GLS-refit':'GLS-reselected',
    'Scalar-D10':'Scalar-D10','Scalar-D6':'Scalar-D6'}
SERIES=[]

def csv(path):return pd.read_csv(path,float_precision='round_trip')
def prep():
    TABLES.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);hs.style();hs.FIG=FIG
def handle(method):
    c,m,ls=STYLE[method]
    return Line2D([],[],color=c,marker=m,ls=ls,mfc=c if method=='our' else 'white',mew=.45,ms=2.4,lw=.95 if method=='our' else .60,label=LABEL[method])
def trace(ax,x,y,method,name,scene,metric):
    col,m,ls=STYLE[method];ax.plot(x,y,color=col,marker=m,ls=ls,mfc=col if method=='our' else 'white',
        mew=.45,ms=2.4,lw=.95 if method=='our' else .60,zorder=8 if method=='our' else 3)
    SERIES.append(dict(figure=name,dataset=scene,method=method,metric=metric,x=list(map(float,x)),y=list(map(float,y))))
def writefig(fig,name):hs.save(fig,name)
def table(name,columns,rows):
    text='\\apptablebody{'+name+'}{\\begin{tabular}{|'+('|'.join(columns))+'|}\\hline\n'
    text+='\n'.join(' & '.join(r)+'\\\\\\hline' for r in rows)+'\n\\end{tabular}}\n'
    (TABLES/f'{name}.tex').write_text(text,encoding='utf8')
def fmt(x,ours=False,best=False,digits=4):
    s=f'{x:.{digits}f}'
    if best:s='\\textbf{'+s+'}'
    if ours:s='\\oursnum{'+s+'}'
    return s
def texname(x):
    return {'PCKV-GRR+public-prior':'PCKV-GRR+prior','public-bias':'Public+bias','public':'Public forecast',
        'GLS-refit':'GLS-reselected','GLS160':'GLS-160','auxiliary':'Auxiliary'}.get(x,x)
def matrix(df,metric,name,keys,methods):
    data=df.pivot(index='method',columns=['dataset','eps'],values=metric)
    cols=[(key,ep) for key in keys for ep in [1.,4.]]
    rows=[['Method']+['\\multicolumn{2}{c|}{'+NAMES[key]+'}' for key in keys],
          ['$\\epsilon$']+['1','4']*3]
    mins=data.loc[methods,cols].min(axis=0)
    for method in methods:
        rows.append([texname(method)]+[fmt(data.loc[method,col],method=='our',abs(data.loc[method,col]-mins[col])<1e-12) for col in cols])
    table(name,['l']+['r']*6,rows)

def legacy():
    df=csv(OUT/'old_gls/analysis/cell_means.csv')
    methods=['Base','GLS160','GLS-refined','Scalar-D10','Scalar-D6','our']
    matrix(df,'rmse','old_gls_nrmse',OLD,methods)
    fig,axes=hs.rowgrid(height=34);hs.legend(fig,[handle(x) for x in ['GLS160','GLS-refined','our']],3)
    for j,(ax,key) in enumerate(zip(axes,OLD)):
        for method in ['GLS160','GLS-refined','our']:
            z=df[(df.dataset==key)&(df.method==method)].sort_values('eps');trace(ax,z.eps,z.rmse,method,'old_gls_precision',key,'NRMSE')
        ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);hs.panel(ax,NAMES[key],'NRMSE' if j==0 else '',r'Budget $\epsilon$')
    writefig(fig,'old_gls_precision')
    dm=csv(OUT/'old_gls/analysis/gls_summary.csv');rows=[['Scene','$\\epsilon$','$\\Delta J$','Initial gradient','Refined gradient']]
    for key in OLD:
        for ep in [1.,4.]:
            z=dm[(dm.dataset==key)&(dm.eps==ep)].iloc[0]
            rows.append([NAMES[key],str(int(ep)),f'{z.objective_decrease_mean:.4f}',f'{z.old_gradient_median:.2g}',f'{z.refined_gradient_median:.2g}'])
    table('old_gls_convergence',['l','c','r','r','r'],rows)
    n=csv(OUT/'reused/native_matched_means.csv').rename(columns={'scene':'dataset'});n.method=n.method.replace({'original':'Base'})
    matrix(n,'rmse','native_bridge',OLD,['public','TIME-DMF','TTDI','GLS','Scalar-D10','Base','auxiliary','our'])
    fig,axes=hs.rowgrid(height=34);hs.legend(fig,[handle(x) for x in ['public','Base','our']],3)
    for j,(ax,key) in enumerate(zip(axes,OLD)):
        for method in ['public','Base','our']:
            z=n[(n.dataset==key)&(n.method==method)].sort_values('eps');trace(ax,z.eps,z.rmse,method,'native_public_bridge',key,'NRMSE')
        ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);hs.panel(ax,NAMES[key],'NRMSE' if j==0 else '',r'Budget $\epsilon$')
    writefig(fig,'native_public_bridge')
    worst=csv(OUT/'reused/stress_worst_cells.csv');labels={'bounded-noise-.1':'Sensor noise','outside-Bernstein':'Skewed clock',
        'value-dependent-participation':'Value-linked activity','public-center-shift':'Center shift','missing-public-history':'Missing history',
        'bimodal_clock':'Bimodal clock','sparse_burst_clock':'Sparse bursts','persistent_sensor_bias':'Persistent bias'}
    rows=[['Stress','Worst scene','$\\epsilon$','Base','our','Change (\\%)']]
    for z in worst.itertuples():rows.append([labels[z.condition],NAMES[z.scene],str(int(z.eps)),fmt(z.original_rmse),fmt(z.our_rmse,True),f'{z.rmse_gain_pct:+.2f}'])
    table('stress_worst',['l','l','c','r','r','r'],rows)

def external_assets():
    df=csv(OUT/'external/analysis/cell_means.csv');methods=['public','public-bias','TIME-DMF','TTDI','PCKV-GRR+public-prior',
        'Scalar-D10','Scalar-D6','GLS160','GLS-refined','GLS-refit','Base','auxiliary','our']
    for metric in ['rmse','mae','mse','physical_rmse','p95','shape_rmse','increment_rmse']:
        matrix(df,metric,'external_'+metric,ORDER,methods)
    gains=csv(OUT/'external/analysis/relative_effects.csv');gains=gains[gains.reference=='Base']
    fig,axs=hs.rowgrid(ncols=6,width=hs.DW,height=36,gap=9.2);hs.legend(fig,[Patch(facecolor=hs.OUR,edgecolor=hs.INK,lw=.2,label='Episode NRMSE'),
        Patch(facecolor=hs.ORANGE,edgecolor=hs.INK,lw=.2,hatch='//',label='Pooled MSE')])
    for group,(col,color,hatch) in enumerate([('rmse_reduction_pct',hs.OUR,''),('mse_reduction_pct',hs.ORANGE,'//')]):
        for j,key in enumerate(ORDER):
            ax=axs[3*group+j];z=gains[gains.dataset==key].sort_values('eps');x=np.arange(2)
            ax.bar(x,z[col],width=.5,color=color,edgecolor=hs.INK,lw=.2,hatch=hatch)
            SERIES.append(dict(figure='external_gain',dataset=key,method='our_vs_Base',metric=col,x=z.eps.tolist(),y=z[col].tolist()))
            ax.axhline(0,color=hs.INK,lw=.42);ax.set_xticks(x,['1','4']);ax.set_xlim(-.6,1.6)
            hs.panel(ax,NAMES[key],'Reduction (%)' if j==0 and group==0 else '',r'Budget $\epsilon$')
    writefig(fig,'external_gain')
    for name,methods,width,height in [('external_branches',['Base','auxiliary','our'],hs.SW,34),
        ('external_strong',['Scalar-D10','Scalar-D6','GLS-refit','our'],hs.DW,36)]:
        fig,axs=hs.rowgrid(width=width,height=height);hs.legend(fig,[handle(x) for x in methods],len(methods))
        for j,(ax,key) in enumerate(zip(axs,ORDER)):
            for method in methods:
                z=df[(df.dataset==key)&(df.method==method)].sort_values('eps');trace(ax,z.eps,z.rmse,method,name,key,'NRMSE')
            ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);hs.panel(ax,NAMES[key],'NRMSE' if j==0 else '',r'Budget $\epsilon$')
        writefig(fig,name)
    pol=read(OUT/'external/policies.json')['policies'];gp=read(OUT/'external/gls_refit_policies.json')['policies'];rows=[['Scene','$\\epsilon$','Auxiliary','$w$','PCKV cells']]
    for key in ORDER:
        for ep in [1.,4.]:
            a=pol[key][str(ep)];partner=a['our']['partner'];short={'candidate':'Structured GLS','candidate_NLL':'Structured NLL','previous_GLS':'Residual GLS','previous_NLL':'Residual NLL',r.t.METHOD:'Trend filter'}
            rows.append([NAMES[key],str(int(ep)),short.get(partner,partner),f'{a["our"]["weight"]:.3f}',str(a['PCKV']['cells'])])
    table('external_policy',['l','c','l','r','c'],rows)
    rows=[['Scene','$\\epsilon$','GLS-160 selection','Refined selection']]
    for key in ORDER:
        for ep in [1.,4.]:rows.append([NAMES[key],str(int(ep)),pol[key][str(ep)]['GLS']['id'].replace('_','\\_'),gp[key][str(ep)]['config']['id'].replace('_','\\_')])
    table('gls_policy',['l','c','l','l'],rows)
    diagnostic=OUT/'external/failure_diagnosis/objective_ray.csv'
    if diagnostic.exists():
        values=csv(diagnostic);rows=[['Diagnostic point','$J(x)$','$\\|D_2x\\|_1$','Window NRMSE']]
        for key,scale,label in [('box_start',None,'Box initialization'),('affine_ray',.1,'Affine slope $0.1\\times$'),
            ('affine_ray',.5,'Affine slope $0.5\\times$'),('returned',None,'Returned auxiliary')]:
            z=values[values.candidate==key]
            if scale is not None:z=z[np.isclose(z.scale,scale)]
            z=z.iloc[0];assert z.feasible
            rows.append([label,f'{z.objective:.9f}',f'{z.curvature_l1:.2g}',f'{z.field_nrmse:.4f}'])
        table('failure_objective',['l','r','r','r'],rows)

def cost():
    df=csv(OUT/'timing/summary.csv');z=df.rename(columns={'total_median_s':'time'})
    matrix(z,'time','timing',ORDER,['public','PCKV-GRR+public-prior','Scalar-D6','Scalar-D10','GLS-refit','TIME-DMF','TTDI','Base','our'])
    fig,axes=hs.rowgrid(height=34);hs.legend(fig,[handle(x) for x in ['Base','GLS-refit','our']],3)
    for j,(ax,key) in enumerate(zip(axes,ORDER)):
        for method in ['Base','GLS-refit','our']:
            a=df[(df.dataset==key)&(df.method==method)].sort_values('eps');trace(ax,a.eps,a.total_median_s,method,'pipeline_time',key,'seconds')
        ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);hs.panel(ax,NAMES[key],'Replay time (s)' if j==0 else '',r'Budget $\epsilon$')
    writefig(fig,'pipeline_time')

def finish():
    save(OUT/'figure_data/plotted_series.json',SERIES)
    save(OUT/'figure_data/geometry.json',hs.RECORDS)
    save(OUT/'figure_data/style_check.json',dict(reference='002_style_aligned/figure_code/style_contract.json',
        reference_sha=sha(ROOT/'outputs/current_manuscript/figure_code/style_contract.json'),
        copied_helper_sha=sha(Path(__file__).with_name('house_style.py')),font='Times New Roman',
        dimensions='88.567871 /181.353258 mm',fixed_canvas=True,our_color=hs.OUR,
        numeric_sources='old_gls/analysis, external/analysis, reused, timing; generated without manual number edits'))
    print('PRESENTATION FILES GENERATED',len(hs.RECORDS),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['legacy','all']);a=ap.parse_args();prep();legacy()
    if a.mode=='all':external_assets();cost()
    finish()
