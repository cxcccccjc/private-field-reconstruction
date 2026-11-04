"""Measured IEEE figures/tables with the retained 001/002 visual contract."""
from completion_env import *
import shutil
hs=module('completion_house_style',ROOT/'work/reviewer_completion_20261015/house_style.py')
plt=hs.plt;Patch=hs.Patch
REP=OUT/'report';FIG=REP/'figures';TAB=REP/'tables';A=OUT/'analysis'
for folder in [REP,FIG,TAB,REP/'styles']:folder.mkdir(parents=True,exist_ok=True)
for fn in ['Ours_C.tex','asset_dependencies.tex','evidence_tables.tex']:
    shutil.copy2(ROOT/'outputs/mainline_decision_20261016/styles'/fn,REP/'styles'/fn)
shutil.copy2(ROOT/'outputs/mainline_decision_20261016/IEEEtran.cls',REP/'IEEEtran.cls')
hs.FIG=FIG;hs.style();plt.rcParams.update({'xtick.labelsize':6.7,'ytick.labelsize':6.7,'axes.labelsize':7.0})
SC=['metro','beijing','occupancy'];SN={'metro':'Traffic','beijing':'Air quality','occupancy':r'CO$_2$'}
CHANNELS=['italy_co','bedroom_co2','indoor_temperature'];CN={'italy_co':'Italian CO','bedroom_co2':r'Bedroom CO$_2$','indoor_temperature':'Indoor temperature'}
METHODS=['TIME-DMF','TTDI','PCKV-GRR+prior','GLS','Scalar-D10','Public persistence','our']
SHORT={'TIME-DMF':'DMF','TTDI':'TTDI','PCKV-GRR+prior':'PCKV','GLS':'GLS','Scalar-D10':'D10','Public persistence':'Pers.','our':'our',
       'Base':'Base','Auxiliary':'Aux.','persistence':'Field-P','same_partition':'Same-P','uniform_clock':'Unif.'}
COLORS=dict(zip(METHODS,['#AAB6BE','#C78552','#A8BFA9','#86769A','#BBB6A5','#727272',hs.OUR]))
COLORS.update(Base='#727272',Auxiliary='#C78552',persistence='#A8BFA9',same_partition='#86769A',uniform_clock='#BBB6A5')
HATCH=dict(zip(METHODS,['///','\\\\','..','xx','--','++','']));HATCH.update(Base='///',Auxiliary='\\\\',persistence='..',same_partition='xx',uniform_clock='--')
LABELS={'persistence':'Last public field','same_partition':'Repeated partition','uniform_clock':'Uniform sampling'}
SERIES=[];TABLES=[]
def csv(name):return pd.read_csv(A/name,float_precision='round_trip')
def record(figure,source,meta,metric,methods,values):
    meta=dict(meta)
    if 'source' in meta:meta['measurement_source']=meta.pop('source')
    SERIES.append(dict(figure=figure,source=source,metric=metric,**meta,methods=methods,values=list(map(float,values))))
def grid(rows=2,cols=3,height=78):
    w=hs.DW;h=height;left,right,bottom,top=10,2,9,11;gx,gy=12,10
    aw=(w-left-right-(cols-1)*gx)/cols;ah=(h-top-bottom-(rows-1)*gy)/rows
    fig=plt.figure(figsize=(w/25.4,h/25.4));axes=[]
    for i in range(rows):
        for j in range(cols):axes.append(fig.add_axes([(left+j*(aw+gx))/w,(h-top-ah-i*(ah+gy))/h,aw/w,ah/h]))
    return fig,axes
def legend(fig,methods,labels=None):
    handles=[Patch(facecolor=COLORS[m],edgecolor=hs.INK,lw=.3,hatch=HATCH.get(m,''),label=labels.get(m,m) if labels else LABELS.get(m,m)) for m in methods]
    hs.legend(fig,handles,ncol=4 if len(methods)>4 else len(methods))
def bars(ax,methods,values,title,metric='NRMSE'):
    for i,(m,v) in enumerate(zip(methods,values)):ax.bar(i,v,width=.71,color=COLORS[m],edgecolor=hs.INK,lw=.3,hatch=HATCH.get(m,''),zorder=3)
    ax.set_xticks(np.arange(len(methods)),[SHORT.get(m,m) for m in methods]);ax.set_xlim(-.7,len(methods)-.3);ax.set_ylim(bottom=0)
    hs.panel(ax,title,metric)
def share_budget_scales(axes):
    for j in range(3):
        hi=max(axes[j].get_ylim()[1],axes[j+3].get_ylim()[1])
        for ax in [axes[j],axes[j+3]]:ax.set_ylim(0,hi)
def comparison(name,file,dimension,items,names,methods=METHODS):
    d=csv(file);fig,axes=grid();legend(fig,methods)
    for i,(ep,key) in enumerate((e,k) for e in [1.,4.] for k in items):
        z=d[(d[dimension]==key)&(d.eps==ep)].set_index('method');vals=[float(z.loc[m,'rmse']) for m in methods]
        bars(axes[i],methods,vals,f'({chr(97+i)}) {names[key]}, $\\epsilon={int(ep)}$')
        record(name,file,{dimension:key,'eps':ep},'rmse',methods,vals)
    share_budget_scales(axes);hs.save(fig,name)
def native_detail():
    file='native_means.csv';d=csv(file);fig,axes=grid(height=78);legend(fig,METHODS)
    for i,(ep,sc) in enumerate((e,k) for e in [1.,4.] for k in SC):
        z=d[(d.scene==sc)&(d.eps==ep)].set_index('method');ax=axes[i];width=.102
        for j,meth in enumerate(METHODS):
            vals=[z.loc[meth,k] for k in ['shape_rmse','increment_rmse']]
            ax.bar(np.arange(2)+(j-3)*width,vals,width=.091,color=COLORS[meth],hatch=HATCH[meth],edgecolor=hs.INK,lw=.25)
            record('native_detail',file,{'scene':sc,'eps':ep,'method':meth},'shape/increment',[meth]*2,vals)
        ax.set_xticks([0,1],['Shape','Increment']);ax.set_xlim(-.6,1.6);ax.set_ylim(bottom=0)
        hs.panel(ax,f'({chr(97+i)}) {SN[sc]}, $\\epsilon={int(ep)}$','NRMSE')
    share_budget_scales(axes);hs.save(fig,'native_detail')
def confirmation():
    d=csv('confirmation_bootstrap_cells.csv');d=d[d.block_length==4]
    fig,axes=hs.rowgrid(ncols=3,width=hs.SW,height=35,bottom=8,gap=8)
    hs.legend(fig,[Patch(facecolor=hs.OUR,edgecolor=hs.INK,lw=.25,label='Episode NRMSE'),Patch(facecolor=hs.ORANGE,edgecolor=hs.INK,lw=.25,hatch='//',label='Pooled MSE')],2)
    for ax,sc in zip(axes,SC):
        for off,metric,col,hatch in [(-.17,'rmse',hs.OUR,''),(.17,'mse',hs.ORANGE,'//')]:
            z=d[(d.scene==sc)&(d.metric==metric)].sort_values('world');ax.bar(z.world+off,z.gain_pct,.32,color=col,hatch=hatch,edgecolor=hs.INK,lw=.25)
            record('confirmation_risk','confirmation_bootstrap_cells.csv',{'scene':sc,'metric_input':metric},'reduction_pct',['our']*len(z),z.gain_pct)
        ax.axhline(0,color=hs.INK,lw=.4);ax.set_xticks(range(6),[str(k) for k in range(6)]);ax.set_xlim(-.6,5.6);hs.panel(ax,SN[sc],'Reduction (%)' if sc==SC[0] else '', 'Condition')
    hs.save(fig,'confirmation_risk')
def sensitivity():
    d=csv('replay_means.csv');fig,axes=grid(height=78);methods=['Base','our'];hs.branch_legend(fig)
    for i,(fam,sc) in enumerate((f,k) for f in ['budget','participation'] for k in SC):
        z=d[(d.family==fam)&(d.scene==sc)];ax=axes[i]
        for method in methods:
            zz=z[z.method==method].copy();zz['x']=zz.eps if fam=='budget' else zz.condition.str.split('=').str[-1].astype(float)
            if fam=='participation':zz=zz[zz.eps==4]
            zz=zz.sort_values('x');ax.plot(zz.x,zz.rmse,color=COLORS[method],marker='s' if method=='our' else 'o',mfc=COLORS[method] if method=='our' else 'white',ms=2.6,lw=.9 if method=='our' else .7,ls='-' if method=='our' else '--')
            record('sensitivity','replay_means.csv',{'scene':sc,'family':fam,'x':zz.x.tolist()},'rmse',[method]*len(zz),zz.rmse)
        ax.set_xticks(sorted(zz.x.unique()));ax.set_ylim(bottom=0);hs.panel(ax,f'({chr(97+i)}) {SN[sc]}','NRMSE',r'Budget $\epsilon$' if fam=='budget' else r'Participation $\rho$')
    hs.save(fig,'sensitivity')
def stress_average():
    d=csv('stress_means.csv');conditions=['bias-positive','bias-negative','drift','reversal','upper-touch'];d=d[d.condition.isin(conditions)].groupby(['scene','eps','method'],as_index=False).rmse.mean()
    d.to_csv(A/'stress_five_shift_means.csv',index=False);comparison('forecast_stress','stress_five_shift_means.csv','scene',SC,SN)
    s=csv('stress_means.csv');methods=['No context fallback','Public persistence','our'];local=['No context fallback','Public persistence','our'];COLORS['No context fallback']='#C78552';HATCH['No context fallback']='//'
    fig,axs=grid(height=78);legend(fig,local)
    for i,(ep,sc) in enumerate((e,k) for e in [1.,4.] for k in SC):
        ax=axs[i]
        for j,meth in enumerate(methods):
            zz=s[(s.scene==sc)&(s.eps==ep)&(s.method==meth)].set_index('condition');vals=[zz.loc[k,'rmse'] for k in ['upper-touch','valid-upper-peak']]
            ax.bar(np.arange(2)+(j-1)*.24,vals,width=.215,color=COLORS[meth],hatch=HATCH[meth],edgecolor=hs.INK,lw=.25)
            record('gate_boundary','stress_means.csv',{'scene':sc,'eps':ep,'conditions':['upper-touch','valid-upper-peak']},'rmse',[meth]*2,vals)
        ax.set_xticks([0,1],['False upper touch','Valid upper peak']);ax.tick_params(axis='x',labelsize=6.5);ax.set_ylim(bottom=0)
        hs.panel(ax,f'({chr(97+i)}) {SN[sc]}, $\\epsilon={int(ep)}$','NRMSE')
    share_budget_scales(axs);hs.save(fig,'gate_boundary')
def cost_figure():
    d=pd.read_csv(OUT/'cost/timing_summary.csv');z=d[(d['mode']=='original')&(d.method=='our')];fig,axes=hs.rowgrid(ncols=3,width=hs.SW,height=36,bottom=8,gap=8)
    stages=['forecast','encoding_aggregation','server'];cols=['#BBB6A5','#C78552',hs.OUR]
    hs.legend(fig,[Patch(facecolor=c,edgecolor=hs.INK,lw=.25,label=l) for c,l in zip(cols,['Forecast','Encode/aggregate','Reconstruction'])],3)
    for ax,sc in zip(axes,SC):
        zz=z[z.scene==sc].sort_values('eps');bot=np.zeros(2)
        for stage,col in zip(stages,cols):
            vals=zz[stage+'_median'].to_numpy();ax.bar([0,1],vals,bottom=bot,width=.56,color=col,edgecolor=hs.INK,lw=.25);bot+=vals
            record('complete_cost','cost/timing_summary.csv',{'scene':sc,'eps':[1,4]},stage,[stage]*2,vals)
        ax.set_xticks([0,1],['1','4']);ax.set_ylim(bottom=0);hs.panel(ax,SN[sc],'Time (s)' if sc==SC[0] else '',r'Budget $\epsilon$')
    hs.save(fig,'complete_cost')
    methods=['TIME-DMF','TTDI','PCKV-GRR+prior','GLS','Scalar-D10','Base','our']
    fig,axes=grid();legend(fig,methods)
    for i,(ep,sc) in enumerate((e,k) for e in [1.,4.] for k in SC):
        zz=d[(d['mode']=='original')&(d.scene==sc)&(d.eps==ep)].set_index('method');vals=[zz.loc[m,'complete_median'] for m in methods]
        bars(axes[i],methods,vals,f'({chr(97+i)}) {SN[sc]}, $\\epsilon={int(ep)}$','Time (s)')
        for j,v in enumerate(vals):
            if v<.02*max(vals):axes[i].text(j,v+.022*max(vals),f'{v:.3f}',ha='center',va='bottom',fontsize=5.7,color=hs.INK)
        record('cost_comparison','cost/timing_summary.csv',{'scene':sc,'eps':ep,'mode':'original'},'complete_median',methods,vals)
    share_budget_scales(axes);hs.save(fig,'cost_comparison')
def fmt(x,ours=False,best=False):
    s=f'{float(x):.4f}';s=r'\textbf{'+s+'}' if best else s
    return r'\oursnum{'+s+'}' if ours else s
def table(name,cols,rows):
    text=r'\apptablebody{'+name+r'}{\begin{tabular}{|'+ '|'.join(cols)+r'|}\hline'+'\n'
    text+='\n'.join(' & '.join(map(str,row))+r' \\ \hline' for row in rows)
    text+='\n'+r'\end{tabular}}'+'\n';(TAB/(name+'.tex')).write_text(text,encoding='utf8');TABLES.append(dict(name=name,rows=rows))
def matrix(name,file,dimension,items,names,methods=METHODS,metric='rmse'):
    d=csv(file);pivot=d.set_index([dimension,'eps','method'])[metric];cols=[(x,e) for x in items for e in [1.,4.]]
    rows=[['Method']+[rf'\multicolumn{{2}}{{c|}}{{{names[x]}}}' for x in items],
          [r'$\epsilon$']+['1','4']*len(items)]
    mini={col:min(pivot.loc[(*col,m)] for m in methods) for col in cols}
    for method in methods:rows.append([LABELS.get(method,method).replace('Public persistence','Persistence').replace('PCKV-GRR+prior','PCKV-GRR+P')]+[fmt(pivot.loc[(*col,method)],method=='our',abs(pivot.loc[(*col,method)]-mini[col])<1e-11) for col in cols])
    table(name,['l']+['r']*len(cols),rows)
def all_tables():
    matrix('native_overall','native_means.csv','scene',SC,SN)
    matrix('native_shape','native_means.csv','scene',SC,SN,metric='shape_rmse');matrix('native_increment','native_means.csv','scene',SC,SN,metric='increment_rmse')
    d=csv('version_consistent_gains.csv');rows=[['Suite','Cells improved','Mean reduction (\\%)']]
    suite_labels={'confirmation':'Confirmation','native':'Native timestamps','transfer':'Additional stations','acquisition_mismatch':'Acquisition mismatch','scaling':'Scale/radius'}
    for _,z in d.iterrows():rows.append([suite_labels[z.suite],f'{int(z.improving_cells)}/{int(z.total_cells)}',f'{z.equal_cell_reduction_pct:.2f}'])
    table('version_replay',['l','c','r'],rows)
    matrix('component_overall','components_means.csv','scene',SC,SN,['Base','Auxiliary','persistence','same_partition','uniform_clock','our'])
    if (A/'channels_means.csv').exists():matrix('channels_overall','channels_means.csv','source',CHANNELS,CN)
    if (A/'stress_five_shift_means.csv').exists():
        matrix('stress_overall','stress_five_shift_means.csv','scene',SC,SN)
        st=csv('stress_means.csv').set_index(['scene','eps','condition','method']).rmse
        rows=[['Scene',r'$\epsilon$',r'\multicolumn{2}{c|}{False upper touch}',r'\multicolumn{2}{c|}{Valid upper peak}'],['','','Before','our','Before','our']]
        for sc in SC:
            for ep in [1.,4.]:
                rows.append([SN[sc],str(int(ep))]+[fmt(st.loc[(sc,ep,co,m)],m=='our') for co in ['upper-touch','valid-upper-peak'] for m in ['No context fallback','our']])
        table('gate_boundary',['l']+['r']*5,rows)
    if (A/'adaptive_means.csv').exists():
        z=csv('adaptive_means.csv').groupby(['scene','eps','method'],as_index=False).mean(numeric_only=True);z.to_csv(A/'adaptive_average.csv',index=False)
        matrix('adaptive_overall','adaptive_average.csv','scene',SC,SN,['TIME-DMF','TTDI','GLS','Scalar-D10','our'])
    if (OUT/'cost/timing_summary.csv').exists():
        z=pd.read_csv(OUT/'cost/timing_summary.csv');rows=[['Scene',r'$\epsilon$','Original','Native','Fallback']]
        for sc in SC:
            for ep in [1.,4.]:
                zz=z[(z.scene==sc)&(z.eps==ep)&(z.method=='our')].set_index('mode')
                rows.append([SN[sc],str(int(ep))]+[f"{zz.loc[k,'complete_median']:.2f}/{zz.loc[k,'complete_p95']:.2f}" for k in ['original','native','fallback']])
        table('cost_complete',['l']+['r']*4,rows)
if __name__=='__main__':
    confirmation();comparison('native_overall','native_means.csv','scene',SC,SN);native_detail();sensitivity()
    comparison('components','components_means.csv','scene',SC,SN,['Base','Auxiliary','persistence','same_partition','uniform_clock','our'])
    if (A/'channels_means.csv').exists():comparison('channels','channels_means.csv','source',CHANNELS,CN)
    if (A/'stress_means.csv').exists():stress_average()
    if (OUT/'cost/timing_summary.csv').exists():cost_figure()
    all_tables()
    if (A/'adaptive_average.csv').exists():comparison('adaptive_attack','adaptive_average.csv','scene',SC,SN,['TIME-DMF','TTDI','GLS','Scalar-D10','our'])
    save(REP/'plotted_series.json',SERIES);save(REP/'figure_geometry.json',hs.RECORDS);save(REP/'table_values.json',TABLES)
    print('Measured figures',len(hs.RECORDS),'tables',len(TABLES),flush=True)
