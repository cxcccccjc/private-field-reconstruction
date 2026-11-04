"""Re-tabulate existing native and stress evidence; no new fits are claimed."""
from supplement_runtime import *
import shutil

def run():
    dest=OUT/'reused';dest.mkdir(exist_ok=True)
    src=ROOT/'outputs/fusion_followup_20261015/analysis'
    paths=[src/n for n in ['native_matched_cases.csv','native_matched_means.csv','paper_suite_gains.csv','paper_suite_family_summary.csv','adaptive_attack_gains.csv']]
    for path in paths:shutil.copy2(path,dest/path.name)
    native=pd.read_csv(dest/'native_matched_means.csv');rows=[]
    for (sc,ep),z in native.groupby(['scene','eps']):
        z=z.set_index('method');a=z.loc['our']
        for ref in ['public','original','auxiliary','GLS','Scalar-D10','TIME-DMF','TTDI']:
            if ref in z.index:rows.append(dict(scene=sc,eps=ep,reference=ref,nrmse_our=a.rmse,nrmse_reference=z.loc[ref,'rmse'],
                nrmse_reduction_pct=float(100*(1-a.rmse/z.loc[ref,'rmse'])),mae_reduction_pct=float(100*(1-a.mae/z.loc[ref,'mae']))))
    pd.DataFrame(rows).to_csv(dest/'native_bridge.csv',index=False)
    gains=pd.read_csv(dest/'paper_suite_gains.csv');sel=gains[gains.family.isin(['stress','acquisition_mismatch'])]
    worst=sel.sort_values('rmse_gain_pct').groupby(['family','condition'],as_index=False).first()
    worst.to_csv(dest/'stress_worst_cells.csv',index=False)
    conditions={
        'bounded-noise-.1': 'Event Gaussian sensor noise sigma=0.1 in training-standardized units, then physical clipping.',
        'outside-Bernstein':'Replace nominal sampling time by Beta(16,2); interpolate the unchanged reference field at that time.',
        'value-dependent-participation':'Activity logit=logit(rho_i)+2*tanh(y-mu(u)); sensor sigma=0.1.',
        'public-center-shift':'Add one training standard deviation to public forecast, then clip to the physical bounds; no radius recalibration.',
        'missing-public-history':'Initialize eight history windows to zero standardized fields; calendar and elapsed-time inputs retained; autoregressive rollout.',
        'bimodal_clock':'Persistent device type Bernoulli(0.5), early probabilities0.8/0.2; rejection-truncated N(0.22,0.05^2)/N(0.77,0.07^2).',
        'sparse_burst_clock':'Equal mixture U(0.08,0.10) and U(0.88,0.90), independent of field.',
        'persistent_sensor_bias':'Persistent N(0,0.1^2) device bias recentered per site; independent event noise sigma=0.05+0.15*u; physical clipping.'}
    pd.DataFrame([dict(condition=k,specification=v) for k,v in conditions.items()]).to_csv(dest/'stress_specifications.csv',index=False)
    source_files=[ROOT/'work/residual_supplement_20261013/run_residual_supplement.py',ROOT/'work/next_round/stress/run_stress.py',
        ROOT/'outputs/manuscript_residual_20261013/supplemental_validation/mismatch/run_mismatch.py']
    save(dest/'provenance.json',dict(created_utc=stamp(),new_experiments=False,
        purpose='Expose existing native public-only bridge, exact stress transformations and worst cells without rerunning or relabeling them as fresh validation.',
        sources={str(p.relative_to(ROOT)):sha(p) for p in paths+source_files}))
    print(pd.DataFrame(rows).query("reference=='public'").to_string(index=False))
    print(worst[['condition','scene','eps','rmse_gain_pct']].to_string(index=False))

if __name__=='__main__':run()
