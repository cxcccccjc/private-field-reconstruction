"""Non-mutating evidence checks plus final PDF rendering for visual QA."""
from runtime import *
import fitz
from PIL import Image,ImageDraw

ct=read(OUT/'contract.json');checks={}
checks['protected_files']={k:sha(ROOT/k)==v for k,v in ct['paper_hashes'].items()}
checks['frozen_core_sources']={k:sha(ROOT/k)==v for k,v in ct['code_hashes'].items()}
assert all(checks['protected_files'].values()) and all(checks['frozen_core_sources'].values())
recon=read(OUT/'reencoding/contract.json');assert sha(Path(__file__).with_name('reencode.py'))==recon['code_sha']
checks['context_source_frozen']=True
checks['public_chronology']={}
for key in ['indoor_co2','outdoor_temperature']:
    meta=read(READERS['fresh']/f'data/{key}.json')
    error_last=max(meta['starts']['error'])+7;public_first=min(meta['starts']['public']);public_last=max(meta['starts']['public'])+7
    targets=[packet(OUT/f'reencoding/target_packets/{job["folder"]}_{r.label(job["case"])}.npz')['start'].item() for job in recon['target_jobs'] if job['case'][0]==key]
    assert error_last<public_first and public_last<min(targets)
    checks['public_chronology'][key]=dict(error_last=error_last,public_first=public_first,public_last=public_last,first_affected_target=min(targets))

cases=[];bad=0
for job in recon['target_jobs']:
    label=job['folder']+'_'+r.label(job['case']);pk=packet(OUT/f'reencoding/target_packets/{label}.npz');v=packet(OUT/f'reencoding/target/{label}.npz')
    z=read(OUT/f'reencoding/target/{label}.json')
    for method,values in v.items():
        if method=='truth':continue
        assert np.isfinite(values).all()
        assert (values>=pk['lo'][:,None,None]-1e-10).all() and (values<=pk['hi'][:,None,None]+1e-10).all()
        mm=metrics(values,v['truth'],pk['std'])
        for k,x in mm.items():assert abs(x-z['metrics'][method][k])<1e-10
        cases.append(dict(case=label,method=method,checked=True))
checks['new_prediction_arrays_checked']=len(cases)
checks['numerical_array_metric_mismatches']=0

stats=pd.read_csv(OUT/'analysis/final_stage_cases.csv')
means=pd.read_csv(OUT/'analysis/final_stage_means.csv')
ks=['scope','phase','dataset','eps','condition','method']
metric_cols=['rmse','mae','mse','physical_rmse','shape_rmse','increment_rmse']
mean2=stats.groupby(ks,as_index=False)[metric_cols].mean()
paired=means.merge(mean2,on=ks,suffixes=('_saved','_recomputed'),validate='one_to_one')
err=max(float(abs(paired[f'{k}_saved']-paired[f'{k}_recomputed']).max()) for k in metric_cols)
assert err<1e-12;checks['max_aggregate_difference']=err

series=read(OUT/'report/final_plotted_series.json')
for item in series:
    if item['figure']=='context_repair':
        arr=means[(means.scope==item['scope'])&(means.dataset==item['dataset'])&(means.method==item['method'])].sort_values('eps')
        assert np.allclose(arr.rmse.to_numpy(),item['y'],rtol=0,atol=1e-12)
    else:
        sat=pd.read_csv(OUT/'analysis/reencoded_saturation.csv')
        sat=sat[(sat.scope==item['scope'])&(sat.dataset==item['dataset'])]
        label='old_active_event_saturation' if item['method']=='old' else 'new_active_event_saturation'
        arr=sat.groupby('eps')[label].mean()*100
        assert np.allclose(arr.to_numpy(),item['y'],rtol=0,atol=1e-10)
checks['final_plot_series_checked']=len(series)

log=(OUT/'report/compile_pass3.log').read_text(encoding='utf8',errors='replace')
assert 'undefined' not in log.lower() and 'Overfull' not in log and 'LaTeX Error' not in log
checks['pdf_build_no_unresolved_references_or_overflow']=True
doc=fitz.open(OUT/'report/solver_completion.pdf');checks['report_pages']=len(doc)
qa=OUT/'report/qa';qa.mkdir(exist_ok=True)
texts=[];thumbs=[];edges=[]
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False);pix.save(qa/f'page_{i+1:02d}.png')
    im=Image.open(qa/f'page_{i+1:02d}.png').convert('RGB');im.thumbnail((510,680));thumbs.append(im.copy())
    texts.append(page.get_text())
    b=page.get_text('blocks');edges.append(dict(page=i+1,blocks=len(b),max_x=max(z[2] for z in b),max_y=max(z[3] for z in b)))
mont=Image.new('RGB',(510*4,700*2),'#cccccc')
for i,im in enumerate(thumbs):mont.paste(im,((i%4)*510,(i//4)*700))
mont.save(qa/'page_overview.png')
(qa/'extracted_text.txt').write_text('\n\n'.join(texts),encoding='utf8')
checks['page_geometry']=edges
save(OUT/'validation/final_integrity.json',checks)
print(json.dumps({k:v for k,v in checks.items() if k not in ['protected_files','frozen_core_sources','page_geometry']},indent=2))
