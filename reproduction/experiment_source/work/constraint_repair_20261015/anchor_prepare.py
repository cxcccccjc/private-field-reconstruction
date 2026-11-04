"""Assemble final result sources without changing any scientific outputs."""
from core import *
import shutil
DEST=OUT/'anchor_revision'

def run():
    full=pd.read_csv(OUT/'original/analysis/full_main_literature_means.csv')
    full=full[full.method!='our'];new=pd.read_csv(DEST/'original/analysis/cell_means.csv')
    new=new[new.method=='our'][['dataset','condition','method','rmse','mae']]
    pd.concat([full,new],ignore_index=True).to_csv(DEST/'original/analysis/full_main_literature_means.csv',index=False)
    shutil.copytree(OUT/'report/styles',DEST/'report/styles',dirs_exist_ok=True)
    shutil.copy2(OUT/'report/fresh_protocol.tex',DEST/'report/fresh_protocol.tex')
    (DEST/'reproduce').mkdir(exist_ok=True)
    shutil.copy2(Path(__file__).with_name('anchor_present.py'),DEST/'reproduce/plot_publication.py')
    shutil.copy2(Path(__file__).parent.parent/'reviewer_completion_20261015/house_style.py',DEST/'reproduce/house_style.py')
    # Complete the trace for the remaining, distinct public-predictor failure.
    tag='indoor_co2_101_0_5_1.0';pk=packet(OUT/f'fresh/external/target_packets/{tag}.npz')
    z=packet(OUT/f'fresh/external/target_results/{tag}.npz')
    dd=packet(OUT/'fresh/external/data/indoor_co2.npz');std=dd['std'];mean=dd['mean']
    names={'truth':z['truth'],'public_forecast':pk['mu'],'Base':z['Base'],'our':z['Anchor-only'],'GLS-refined':z['GLS-refined']}
    summary={}
    for name,value in names.items():
        physical=value*std[:,None,None]+mean[:,None,None]
        summary[name]=dict(physical_minimum=float(physical.min()),physical_maximum=float(physical.max()),**metrics(value,z['truth'],std))
    save(DEST/'remaining_public_forecast_failure.json',dict(case=tag,values=summary,
        interpretation='The public autoregressive forecast already reaches its physical cap before report decoding. The retained positive fusion weight passes part of that level to the output. This is distinct from the unpenalized auxiliary affine direction fixed here. No universal absence-of-extreme-output claim is justified.'))
    vals={'node':np.arange(z['truth'].size)}
    vals.update({k:(v*std[:,None,None]+mean[:,None,None]).ravel() for k,v in names.items()})
    pd.DataFrame(vals).to_csv(DEST/'remaining_public_forecast_failure.csv',index=False)
    save(DEST/'figure_contract.json',dict(backend='Python, retained manuscript house_style.py',
        style='Times New Roman; teal filled squares for our; gray hollow circles for Base; boxed axes and legends; exact original table/badge macros.',
        claims=['Matched original saturation failure is removed','Nullspace cost grows on unidentifiable affine rays','All original condition means remain below Base','New-source negative results and rejected fixed-range candidate remain visible'],
        dimensions_mm=dict(single_column=88.567871,double_column=181.353258),
        exports=['CSV','editable SVG','vector PDF','600 dpi PNG','source'],
        scope='All new-source evidence is post-selection validation for choosing Anchor-only. No independent post-selection confirmation or SOTA claim.',
        no_fixed_public_error_envelope_in_selected_method=True))
    print('FINAL DATA AND PORTABLE SOURCE PREPARED',flush=True)

if __name__=='__main__':run()
