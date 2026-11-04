"""P4 bars and our-group shading, original axes/legends, compact panels.

Data are copied unchanged. No training, statistical re-estimation, or selection.
Run beside data/ and original_house_style.py to reproduce the exported figures.
"""
from pathlib import Path
import sys, shutil, json, importlib.util, re
import numpy as np
import pandas as pd
from matplotlib.text import Text

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1] if HERE.parent.name=='work' else None
OUT=ROOT/'outputs/maintext_visual_plan_20261016' if ROOT else HERE
SOURCE=ROOT/'outputs/comprehensive_completion_20261016' if ROOT else None
OUT.mkdir(parents=True,exist_ok=True)
if ROOT:
    shutil.copy2(ROOT/'work/reviewer_completion_20261015/house_style.py',OUT/'original_house_style.py')
spec=importlib.util.spec_from_file_location('original_house_style',OUT/'original_house_style.py')
hs=importlib.util.module_from_spec(spec);spec.loader.exec_module(hs)
plt=hs.plt;Patch=hs.Patch;Line2D=hs.Line2D
DATA=OUT/'data';FIG=OUT/'figures'
for d in [DATA,FIG,OUT/'tables',OUT/'styles',OUT/'primary_tables',OUT/'qa']:d.mkdir(exist_ok=True)
W=hs.SW
SC=['metro','beijing','occupancy'];SN={'metro':'Traffic','beijing':'Air quality','occupancy':r'CO$_2$'}
CH=['italy_co','bedroom_co2','indoor_temperature'];CN={'italy_co':'Italian CO','bedroom_co2':r'Bedroom CO$_2$','indoor_temperature':'Indoor temp.'}
METHODS=['TIME-DMF','TTDI','PCKV-GRR+prior','GLS','Scalar-D10','Public persistence','our']
P4=['#508BC1','#D89A64','#61A797','#C17F8A','#B8A868','#7F8D9A','#73549B']
COLORS=dict(zip(METHODS,P4));COLORS.update(Base=P4[5],Auxiliary=P4[1],persistence=P4[2],same_partition=P4[3],uniform_clock=P4[4])
COLORS['No context fallback']=P4[1]
HATCH=dict(zip(METHODS,['///','\\\\','..','xx','--','++','']))
HATCH.update(Base='///',Auxiliary='\\\\',persistence='..',same_partition='xx',uniform_clock='--')
HATCH['No context fallback']='//'
LABELS={'persistence':'Last public field','same_partition':'Repeated partition','uniform_clock':'Uniform sampling'}
SERIES=[];GEOMETRY=[];WARNINGS=[];BAR_STYLES=[];LEGEND_ALIGNMENT=[];PANEL_LABEL_QA=[]

def csv(name):return pd.read_csv(DATA/name,float_precision='round_trip')

def style():
    hs.style()
    # These three overrides are also in the original complete-validation renderer.
    plt.rcParams.update({'xtick.labelsize':6.7,'ytick.labelsize':6.7,'axes.labelsize':7.0})

def grid(height=34,top=11.2,bottom=4.6,rows=1,gap_y=9.3):
    left,right,gap=8.8,1.6,7.3
    aw=(W-left-right-2*gap)/3;ah=(height-top-bottom-(rows-1)*gap_y)/rows
    fig=plt.figure(figsize=(W/25.4,height/25.4));axes=[]
    for i in range(rows):
        for j in range(3):
            ax=fig.add_axes([(left+j*(aw+gap))/W,(height-top-ah-i*(ah+gap_y))/height,aw/W,ah/height])
            for side in ['left','right','top','bottom']:ax.spines[side].set_visible(True)
            axes.append(ax)
    return fig,axes

def legend(fig,methods,numbered=True):
    handles=[Patch(fc=COLORS[m],ec=hs.INK,lw=.3,
                   label=(f'{i+1} ' if numbered else '')+LABELS.get(m,m)) for i,m in enumerate(methods)]
    hs.legend(fig,handles,ncol=4 if len(methods)>4 else len(methods))

def p4_shadow(ax,center,halfwidth=.44):
    band=ax.axvspan(center-halfwidth,center+halfwidth,color='#F0F2F4',lw=0,zorder=0)
    band.set_gid('our-background-shading')

def p4_bar(ax,position,value,method,eps,width=.345):
    color=COLORS[method];face='white' if eps==1 else color
    linewidth=.65 if method=='our' else (.48 if eps==1 else .25)
    bar=ax.bar(position,value,width=width,fc=face,ec=color,lw=linewidth,zorder=3)[0]
    BAR_STYLES.append(dict(method=method,eps=eps,face=list(bar.get_facecolor()),edge=list(bar.get_edgecolor()),
                          linewidth=bar.get_linewidth(),hatch=bar.get_hatch()))

def record(name,source,metric,meta,methods,values):
    SERIES.append(dict(figure=name,source=source,metric=metric,metadata=meta,methods=list(methods),values=[float(v) for v in values]))

def move_panel_labels_below(fig,name):
    """Translate complete axes vertically; keep their dimensions and limits.

    The old title band becomes space above the plot. A 2.6 mm translation
    provides a matching caption band below without changing the fixed canvas.
    Insets keep their existing size; their labels also move below the axes.
    """
    height=fig.get_figheight()*25.4
    shift_mm=2.6
    dy=shift_mm/height
    for ax in fig.axes:
        p=ax.get_position()
        ax.set_position([p.x0,p.y0+dy,p.width,p.height])
    # Sensitivity's dashed connectors are in figure coordinates, so move them
    # with the axes. Neither their shape nor the linked interval changes.
    if name=='sensitivity':
        for artist in fig.artists:
            if isinstance(artist,Line2D):
                artist.set_ydata(np.asarray(artist.get_ydata())+dy)
    labels=[]
    for ax in fig.axes:
        for t in list(ax.texts):
            if re.match(r'^\([a-z]\) ',t.get_text()) or t.get_text()=='Zoom (linear)':
                labels.append((ax,t.get_text(),t.get_fontsize()))
                t.remove()
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for ax,text,font in labels:
        ticktexts=[t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        candidates=ticktexts+([ax.xaxis.label] if ax.get_xlabel() else [])
        bottom=min(t.get_window_extent(renderer).y0 for t in candidates)
        # 0.45 mm separation from the lowest x-axis text, with editable text.
        label_top=bottom-0.45/25.4*fig.dpi
        x=(ax.get_position().x0+ax.get_position().x1)/2
        y=fig.transFigure.inverted().transform((0,label_top))[1]
        label=fig.text(x,y,text,ha='center',va='top',fontsize=font)
        label.set_gid('below-panel-label')
        fig.canvas.draw()
        b=label.get_window_extent(renderer)
        PANEL_LABEL_QA.append(dict(figure=name,label=text,
            axis_bounds=list(ax.get_position().bounds),label_bounds_px=list(b.bounds),
            axis_bottom_px=ax.get_window_extent(renderer).y0,
            xlabel_bottom_px=bottom,label_top_px=b.y1,
            gap_mm=(bottom-b.y1)/fig.dpi*25.4,
            canvas_mm=[fig.get_figwidth()*25.4,height],
            axis_vertical_translation_mm=shift_mm))

def save(fig,name):
    move_panel_labels_below(fig,name)
    if name=='sensitivity':
        path=OUT/'qa/fig8_axis_geometry.json'
        geometry=json.loads(path.read_text(encoding='utf8'))
        for i,pair in enumerate(geometry['pairs']):
            pair['main']['bounds']=list(fig.axes[2*i].get_position().bounds)
            pair['zoom']['bounds']=list(fig.axes[2*i+1].get_position().bounds)
        geometry['axis_vertical_translation_mm']=2.6
        geometry['panel_label_position']='below the corresponding x-axis text'
        path.write_text(json.dumps(geometry,indent=2),encoding='utf8')
    # Center the legend over the complete plotting span, not the page/canvas.
    # Font, natural frame width, number of columns, handles and labels stay fixed.
    axis_left=min(ax.get_position().x0 for ax in fig.axes)
    axis_right=max(ax.get_position().x1 for ax in fig.axes)
    plot_center=(axis_left+axis_right)/2
    for lg in fig.legends:
        lg.set_bbox_to_anchor((plot_center,.995),transform=fig.transFigure)
    # Out-of-range automatic tick objects are not drawn; remove them for QA.
    for ax in fig.axes:
        lo,hi=ax.get_ylim();ax.set_yticks([v for v in ax.get_yticks() if lo<=v<=hi])
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bad=[];box=fig.bbox
    for t in fig.texts:
        if t.get_gid()=='below-panel-label':
            labelbox=t.get_window_extent(renderer)
            assert all(not labelbox.overlaps(ax.get_window_extent(renderer)) for ax in fig.axes),(name,t.get_text())
    for t in fig.findobj(match=Text):
        if not t.get_visible() or not t.get_text():continue
        b=t.get_window_extent(renderer)
        if b.x0<-.7 or b.y0<-.7 or b.x1>box.width+.7 or b.y1>box.height+.7:
            bad.append({'text':t.get_text(),'bounds':list(b.bounds)})
    for l in fig.legends:
        b=l.get_window_extent(renderer)
        if b.x0<0 or b.x1>box.width:bad.append({'legend_overflow':list(b.bounds)})
        legend_center=(b.x0+b.x1)/2
        expected_center=fig.transFigure.transform((plot_center,0))[0]
        assert abs(legend_center-expected_center)<1e-5
        limits=[fig.transFigure.transform((v,0))[0] for v in [axis_left,axis_right]]
        assert b.x0>=limits[0]-.01 and b.x1<=limits[1]+.01, (name,b.bounds,limits)
        LEGEND_ALIGNMENT.append(dict(figure=name,axis_left_mm=axis_left*W,axis_right_mm=axis_right*W,
            reference_center_mm=plot_center*W,legend_center_mm=legend_center/box.width*W,
            legend_left_mm=b.x0/box.width*W,legend_right_mm=b.x1/box.width*W,
            center_error_mm=abs(legend_center-expected_center)/box.width*W))
    WARNINGS.extend(dict(figure=name,**b) for b in bad)
    for extension in ['pdf','svg']:fig.savefig(FIG/f'{name}.{extension}')
    fig.savefig(FIG/f'{name}.png',dpi=600);fig.savefig(FIG/f'{name}_preview.png',dpi=250)
    GEOMETRY.append(dict(figure=name,width_mm=W,height_mm=fig.get_figheight()*25.4,
       panels=len(fig.axes),axes=[dict(bounds=list(ax.get_position().bounds),height_mm=ax.get_position().height*fig.get_figheight()*25.4,
           ylim=list(ax.get_ylim()),our_shadow_bands=sum(p.get_gid()=='our-background-shading' for p in ax.patches),
           spines={s:{'visible':ax.spines[s].get_visible(),'linewidth':ax.spines[s].get_linewidth()} for s in ax.spines}) for ax in fig.axes],
       legend_boxed=all(l.get_frame_on() for l in fig.legends),legend_linewidths=[l.get_frame().get_linewidth() for l in fig.legends],
       tick_font_pt=6.7,panel_title_font_pt=7.2,legend_font_pt=7.0,qa_warnings=len(bad)))
    plt.close(fig)

def comparison(name,file,dimension,items,names,methods=METHODS,metric='rmse',ylabel='NRMSE'):
    d=csv(file)
    if file=='timing_summary.csv':d=d[d['mode']=='original']
    fig,axes=grid();legend(fig,methods)
    for i,key in enumerate(items):
        maximum=0
        p4_shadow(axes[i],methods.index('our'))
        for j,m in enumerate(methods):
            for k,eps in enumerate([1,4]):
                z=d[(d[dimension]==key)&(d.eps==eps)].set_index('method');v=float(z.loc[m,metric]);maximum=max(maximum,v)
                p4_bar(axes[i],j+(-.195 if k==0 else .195),v,m,eps)
        axes[i].set_xticks(range(len(methods)),[str(j+1) for j in range(len(methods))]);axes[i].set_xlim(-.63,len(methods)-.37)
        axes[i].set_ylim(0,maximum*1.12)
        hs.panel(axes[i],f'({chr(97+i)}) {names[key]}',ylabel if i==0 else '')
        for eps in [1,4]:
            z=d[(d[dimension]==key)&(d.eps==eps)].set_index('method')
            record(name,file,metric,{dimension:key,'eps':eps,'mode':'original' if file=='timing_summary.csv' else None},methods,[z.loc[m,metric] for m in methods])
    save(fig,name)

def gate():
    methods=['No context fallback','Public persistence','our'];d=csv('stress_means.csv')
    fig,axes=grid(height=30,top=7.5,bottom=4.6);legend(fig,methods,numbered=False)
    for i,scene in enumerate(SC):
        maximum=0
        for condition_index,condition in enumerate(['upper-touch','valid-upper-peak']):
            center=condition_index*1.45
            p4_shadow(axes[i],center+.31,halfwidth=.15)
            for j,m in enumerate(methods):
                for k,eps in enumerate([1,4]):
                    z=d[(d.scene==scene)&(d.eps==eps)&(d.condition==condition)].set_index('method')
                    value=float(z.loc[m,'rmse']);maximum=max(maximum,value)
                    pos=center+(j-1)*.31+(-.075 if k==0 else .075)
                    p4_bar(axes[i],pos,value,m,eps,width=.135)
            for eps in [1,4]:
                z=d[(d.scene==scene)&(d.eps==eps)&(d.condition==condition)].set_index('method')
                record('gate_boundary','stress_means.csv','rmse',{'scene':scene,'eps':eps,'condition':condition},methods,[z.loc[m,'rmse'] for m in methods])
        axes[i].set_xticks([0,1.45],['False','Valid']);axes[i].set_xlim(-.55,2);axes[i].set_ylim(0,maximum*1.12)
        hs.panel(axes[i],f'({chr(97+i)}) {SN[scene]}','NRMSE' if i==0 else '')
    save(fig,'gate_boundary')

def confirmation():
    d=csv('confirmation_bootstrap_cells.csv');d=d[d.block_length==4]
    fig,axes=grid(height=31,top=7.5,bottom=7.4)
    hs.legend(fig,[Patch(fc=P4[-1],ec=hs.INK,lw=.25,label='Episode NRMSE'),
                   Patch(fc=P4[1],ec=hs.INK,lw=.25,hatch='//',label='Pooled MSE')],2)
    for i,scene in enumerate(SC):
        for delta,metric,col,hatch in [(-.17,'rmse',P4[-1],''),(.17,'mse',P4[1],'//')]:
            z=d[(d.scene==scene)&(d.metric==metric)].sort_values('world')
            axes[i].bar(z.world+delta,z.gain_pct,.32,color=col,hatch=hatch,edgecolor=hs.INK,lw=.25)
            record('confirmation_risk','confirmation_bootstrap_cells.csv','gain_pct',{'scene':scene,'metric':metric,'block_length':4,'world':z.world.tolist()},['our']*len(z),z.gain_pct)
        axes[i].axhline(0,color=hs.INK,lw=.4);axes[i].set_xticks(range(6),[str(x) for x in range(6)]);axes[i].set_xlim(-.6,5.6)
        hs.panel(axes[i],f'({chr(97+i)}) {SN[scene]}','Reduction (%)' if i==0 else '','Condition')
    save(fig,'confirmation_risk')

def cost_stages():
    d=csv('timing_summary.csv');d=d[(d['mode']=='original')&(d.method=='our')]
    stages=['forecast','encoding_aggregation','server'];labels=['Forecast','Encode/aggregate','Reconstruction'];cols=[P4[4],P4[1],P4[-1]]
    fig,axes=grid(height=31,top=7.5,bottom=7.4)
    hs.legend(fig,[Patch(fc=c,ec=hs.INK,lw=.25,label=l) for c,l in zip(cols,labels)],3)
    for i,scene in enumerate(SC):
        z=d[d.scene==scene].sort_values('eps');bottom=np.zeros(2)
        for stage,c in zip(stages,cols):
            vals=z[stage+'_median'].to_numpy();axes[i].bar([0,1],vals,bottom=bottom,width=.56,color=c,ec=hs.INK,lw=.25);bottom+=vals
            record('complete_cost','timing_summary.csv',stage+'_median',{'scene':scene,'mode':'original','eps':[1,4]},['our','our'],vals)
        axes[i].set_xticks([0,1],['1','4']);axes[i].set_ylim(0,max(bottom)*1.12)
        hs.panel(axes[i],f'({chr(97+i)}) {SN[scene]}','Time (s)' if i==0 else '',r'Budget $\epsilon$')
    save(fig,'complete_cost')

def sensitivity():
    """Six main/zoom pairs with the exact axis geometry of 001/E02_BST.

    Only presentation changes: the 42 series / 168 means are unchanged.
    Zoom limits use the same method-blind pooled-quantile rule in every pair.
    Tested settings are equally spaced, as in the retained manuscript figure.
    """
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import LogLocator, NullLocator, FuncFormatter
    d=csv('sensitivity_means.csv')
    height=88.6
    left,right,gap=8.5,1.6,7.3
    aw=(W-left-right-2*gap)/3
    main_h,zoom_h,pair_gap,row_stride=14.4,9.2,6.6,40.2
    fig=plt.figure(figsize=(W/25.4,height/25.4))
    methods=['TIME-DMF','TTDI','PCKV-GRR+prior','GLS','Scalar-D10','Base','our']
    markers=dict(zip(methods,['^','v','D','P','X','o','s']))
    lines=dict(zip(methods,['-','--','-.',':',(0,(3,1,1,1)),'--','-']))
    hs.legend(fig,[Line2D([],[],color=COLORS[m],ls=lines[m],marker=markers[m],
        mfc=COLORS[m] if m=='our' else 'white',mew=.45,ms=2.3,lw=.85 if m=='our' else .65,label=m) for m in methods],4)
    pairs=[]
    for i,(family,scene) in enumerate((f,s) for f in ['budget','participation'] for s in SC):
        row,col=divmod(i,3)
        xleft=left+col*(aw+gap)
        zoom_top=11.2+row*row_stride
        zoom_bottom=height-zoom_top-zoom_h
        main_bottom=zoom_bottom-pair_gap-main_h
        ax=fig.add_axes([xleft/W,main_bottom/height,aw/W,main_h/height])
        zoom=fig.add_axes([xleft/W,zoom_bottom/height,aw/W,zoom_h/height])
        ax.set_gid(f'panel-{chr(97+i)}-main')
        zoom.set_gid(f'panel-{chr(97+i)}-zoom')
        z=d[(d.family==family)&(d.scene==scene)]
        data={}
        for m in methods:
            zz=z[z.method==m].copy()
            if family=='participation':zz=zz[zz.eps==4]
            zz['x']=zz.eps if family=='budget' else zz.condition.str.split('=').str[-1].astype(float)
            zz=zz.sort_values('x')
            data[m]=(zz.x.to_numpy(),zz.rmse.to_numpy())
            record('sensitivity','sensitivity_means.csv','rmse',{'scene':scene,'family':family,'method':m,'eps':4 if family=='participation' else None,'x':zz.x.tolist()},[m]*len(zz),zz.rmse)
        ticks=data[methods[0]][0]
        assert all(np.array_equal(ticks,data[m][0]) for m in methods)
        assert len(ticks)==4 and all(np.all(data[m][1]>0) for m in methods)
        x=np.arange(len(ticks),dtype=float)
        values=np.concatenate([data[m][1] for m in methods])
        lower=float(values.min());upper=float(np.quantile(values,.60))
        pad=.06*(upper-lower)
        zoom_limits=(lower-pad,upper+pad)
        for axis in [ax,zoom]:
            axis.set_xlim(0,3)
            for side in ['left','right','top','bottom']:axis.spines[side].set_visible(True)
        hs.panel(ax,f'({chr(97+i)}) {SN[scene]}','NRMSE' if col==0 else '',
                 r'Budget $\epsilon$' if family=='budget' else r'Participation $\rho$')
        hs.panel(zoom,'Zoom (linear)')
        ax.set_yscale('log')
        ax.set_ylim(float(values.min()*.85),float(values.max()*1.14))
        ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,3,5,7),numticks=8))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
        zoom.set_ylim(*zoom_limits)
        labels=[f'{v:g}'.lstrip('0') if 0<v<1 else f'{v:g}' for v in ticks]
        ax.set_xticks(x,labels)
        zoom.set_xticks([0,3],[labels[0],labels[-1]])
        for axis in [ax,zoom]:
            axis.tick_params(axis='both',labelsize=6.3,pad=.85)
            axis.xaxis.label.set_size(6.9);axis.yaxis.label.set_size(6.9)
        for m in methods:
            y=data[m][1]
            kwargs=dict(color=COLORS[m],marker=markers[m],mfc=COLORS[m] if m=='our' else 'white',
                        mew=.45,ms=2.6,lw=.9 if m=='our' else .7,ls=lines[m],zorder=5 if m=='our' else 3)
            mainline,=ax.plot(x,y,clip_on=False,**kwargs)
            mainline.set_gid(f'{family}-{scene}-{m}-all-points')
            zoomline,=zoom.plot(x,y,clip_on=True,**kwargs)
            zoomline.set_gid(f'{family}-{scene}-{m}-zoom-same-data')
            # Endpoint symbols should remain complete, without drawing points
            # outside the explicitly marked zoom range.
            visible=(y>=zoom_limits[0])&(y<=zoom_limits[1])
            zoom.plot(x[visible],y[visible],ls='none',marker=markers[m],color=COLORS[m],
                      mfc=COLORS[m] if m=='our' else 'white',mew=.45,ms=2.6,
                      zorder=kwargs['zorder'],clip_on=False)
            assert np.array_equal(mainline.get_ydata(),zoomline.get_ydata())
        box=Rectangle((0,zoom_limits[0]),3,zoom_limits[1]-zoom_limits[0],
                      fill=False,ec=hs.GRAY,lw=.42,ls=(0,(2,1.8)),zorder=2,clip_on=False)
        ax.add_patch(box)
        fig.canvas.draw()
        mainbox=ax.get_position();zoombox=zoom.get_position()
        yband=fig.transFigure.inverted().transform(ax.transData.transform((3,zoom_limits[1])))[1]
        xright=mainbox.x1;outside=xright+1.0/W
        connector=Line2D([xright,outside,outside,xright],[zoombox.y1,zoombox.y1,yband,yband],
                         transform=fig.transFigure,color=hs.GRAY,lw=.42,ls=(0,(2,1.8)),zorder=1,clip_on=False)
        fig.add_artist(connector)
        pairs.append(dict(panel=chr(97+i),scene=scene,family=family,
            main=dict(width_mm=aw,height_mm=main_h,aspect=aw/main_h,bounds=list(mainbox.bounds),yscale='log'),
            zoom=dict(width_mm=aw,height_mm=zoom_h,aspect=aw/zoom_h,bounds=list(zoombox.bounds),yscale='linear',ylim=list(zoom_limits)),
            x_values=ticks.tolist(),x_display='equally spaced tested settings',
            zoom_rule='min to pooled 60th percentile across all seven methods and four settings, padded by 6% of this span'))
    (OUT/'qa/fig8_axis_geometry.json').write_text(json.dumps(dict(width_mm=W,height_mm=height,
        reference='001/assets/E02_BST.svg',main_axis_mm=[aw,main_h],zoom_axis_mm=[aw,zoom_h],
        pair_gap_mm=pair_gap,column_gap_mm=gap,pairs=pairs),indent=2),encoding='utf8')
    save(fig,'sensitivity')
    GEOMETRY[-1].update(tick_font_pt=6.3,axis_label_font_pt=6.9,main_panels=6,zoom_panels=6,
                        main_axis_mm=[aw,main_h],zoom_axis_mm=[aw,zoom_h])


def fig8_only():
    """Update Fig. 8 and its metadata without touching any other figure."""
    existing={name:json.loads((OUT/name).read_text(encoding='utf8'))
              for name in ['plotted_series.json','figure_geometry.json','layout_qa.json']}
    style();sensitivity()
    for name,new in [('plotted_series.json',SERIES),('figure_geometry.json',GEOMETRY),('layout_qa.json',WARNINGS)]:
        value=[item for item in existing[name] if item.get('figure')!='sensitivity']+new
        (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
    manifest=pd.read_csv(OUT/'figure_manifest.csv')
    manifest.loc[manifest.figure=='sensitivity','height_mm']=88.6
    manifest.loc[manifest.figure=='sensitivity','panels']=12
    manifest.to_csv(OUT/'figure_manifest.csv',index=False)
    print(json.dumps(dict(updated='Fig. 8 only',series=len(SERIES),means=sum(len(v['values']) for v in SERIES),
                         main_panels=6,zoom_panels=6,layout_warnings=WARNINGS)),flush=True)


def native_temporal():
    """Combine the two distinct temporal-error metrics with one shared legend."""
    d=csv('native_means.csv')
    fig,axes=grid(height=58.8,top=11.2,bottom=4.6,rows=2,gap_y=6.6)
    legend(fig,METHODS)
    for row,(metric,ylabel) in enumerate([('shape_rmse','Shape error'),('increment_rmse','Increment error')]):
        for col,scene in enumerate(SC):
            i=row*3+col;ax=axes[i];maximum=0
            p4_shadow(ax,METHODS.index('our'))
            for j,m in enumerate(METHODS):
                for k,eps in enumerate([1,4]):
                    z=d[(d.scene==scene)&(d.eps==eps)].set_index('method')
                    value=float(z.loc[m,metric]);maximum=max(maximum,value)
                    p4_bar(ax,j+(-.195 if k==0 else .195),value,m,eps)
            ax.set_xticks(range(len(METHODS)),[str(j+1) for j in range(len(METHODS))])
            ax.set_xlim(-.63,len(METHODS)-.37);ax.set_ylim(0,maximum*1.12)
            hs.panel(ax,f'({chr(97+i)}) {SN[scene]}',ylabel if col==0 else '')
            for eps in [1,4]:
                z=d[(d.scene==scene)&(d.eps==eps)].set_index('method')
                record('native_temporal','native_means.csv',metric,{'scene':scene,'eps':eps,'mode':None},
                       METHODS,[z.loc[m,metric] for m in METHODS])
    save(fig,'native_temporal')

def main():
    style()
    comparison('components','components_means.csv','scene',SC,SN,
               ['Base','Auxiliary','persistence','same_partition','uniform_clock','our'])
    comparison('cost_comparison','timing_summary.csv','scene',SC,SN,
               ['TIME-DMF','TTDI','PCKV-GRR+prior','GLS','Scalar-D10','Base','our'],
               metric='complete_median',ylabel='Time (s)')
    confirmation();sensitivity();native_temporal()
    for name,value in [('plotted_series.json',SERIES),('figure_geometry.json',GEOMETRY),
                       ('layout_qa.json',WARNINGS),('palette.json',COLORS),
                       ('bar_styles.json',BAR_STYLES),('qa/legend_alignment.json',LEGEND_ALIGNMENT),
                       ('qa/panel_label_layout.json',PANEL_LABEL_QA)]:
        (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({'figures':len(GEOMETRY),'series':len(SERIES),
                      'layout_warnings':len(WARNINGS),'panel_labels':len(PANEL_LABEL_QA)}),flush=True)

if __name__=='__main__':main()
