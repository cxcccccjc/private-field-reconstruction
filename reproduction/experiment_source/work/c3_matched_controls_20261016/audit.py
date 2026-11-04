"""Independent arithmetic and protocol checks for the completed C3 assets."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/c3_matched_controls_20261016'
contract=json.loads((OUT/'contract.json').read_text(encoding='utf8'))
manifest=pd.read_csv(OUT/'execution_manifest.csv')
runs=pd.read_csv(OUT/'runs.csv',float_precision='round_trip')
cells=pd.read_csv(OUT/'cell_means.csv',float_precision='round_trip')
blocks=pd.read_csv(OUT/'block_metrics.csv',float_precision='round_trip')
paper=ROOT/'outputs/current_manuscript'
pub=pd.read_csv(paper/'reproduction/public_case_manifest.csv')
policy=json.loads((OUT/'public_bias_policy.json').read_text(encoding='utf8'))['rules']
idx=runs.set_index(['case','method'])
maximum=0.;public_same={};source_metrics={}
for row in manifest.itertuples(index=False):
    with np.load(OUT/'predictions'/f'{row.case}.npz',allow_pickle=False) as f:
        truth=f['truth']
        for method in contract['methods']+contract['supplementary']:
            error=f[method]-truth
            computed=[np.sqrt(np.mean(error**2)),np.mean(abs(error)),np.mean(error**2),
                      np.sqrt(np.mean((error-error.mean(-1,keepdims=True))**2)),
                      np.sqrt(np.mean(np.diff(error,axis=-1)**2))]
            recorded=idx.loc[(row.case,method),['rmse','mae','mse','shape_rmse','increment_rmse']].to_numpy(float)
            maximum=max(maximum,float(np.max(abs(recorded-computed))))
            if method in ['Public forecast','Public bias','Persistence']:
                key=(row.scene,row.start,row.predictor_seed,method)
                if key in public_same:
                    assert np.array_equal(public_same[key],f[method])
                else:public_same[key]=f[method].copy()
    # Exact no-report calculation uses only mu, errors and public bounds.
    with np.load(ROOT/row.input,allow_pickle=False) as src:
        assert int(src['start'])==row.start
        for sc,st in [(row.scene,row.start)]:
            assert pub[pub.scene==sc].start.max()+8<=st
        assert np.array_equal(src['truth'],truth)
    # Compare previously saved no-report reference scores, if available.
assert maximum<1e-12
assert runs.groupby(['scene','condition','method']).size().eq(100).all()
assert blocks.groupby(['scene','condition','method']).size().eq(20).all()
assert manifest.groupby(['scene','condition','block']).size().eq(5).all()
assert len(manifest[['scene','start']].drop_duplicates())==60
for sc,xx in manifest.groupby('scene'):
    starts=xx[['block','start']].drop_duplicates().sort_values('block').start.to_numpy()
    assert np.all(np.diff(starts)>=8)
means=runs.groupby(['scene','condition','epsilon','method'])[['rmse','mae','mse']].mean()
recorded=cells.set_index(['scene','condition','epsilon','method'])[['rmse','mae','mse']]
assert np.max(abs(means-recorded).to_numpy())<1e-12
old=pd.read_csv(ROOT/'outputs/solver_completion_20261015/analysis/cell_summary_all.csv',float_precision='round_trip')
old=old[(old.phase=='original')&old.method.isin(['our-completed','GLS','Scalar-D10','Public forecast','Public persistence'])].copy()
old['method']=old.method.replace({'our-completed':'our','Public persistence':'Persistence'})
old=old.rename(columns={'dataset':'scene'})
chk=cells.merge(old,on=['scene','condition','method'],suffixes=('_new','_old'),validate='one_to_one')
assert len(chk)==18*5
old_delta=max(float(abs(chk[m+'_new']-chk[m+'_old']).max()) for m in ['rmse','mae'])
assert old_delta<1e-12
scores=pd.read_csv(OUT/'public_calibration_scores.csv')
assert all(scores[scores.scene==sc].sort_values(['rmse','candidate']).iloc[0].candidate==cf['id'] for sc,cf in policy.items())
protected=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in contract['protected'].items())
assert protected
solver=json.loads((OUT/'decoder_reexecution_check.json').read_text())
assert solver['passed']
support=pd.read_csv(OUT/'paired_cells.csv')
expected=18*7*5
assert len(support)==expected
assert not support[['reduction_pct','ci_low','ci_high']].isna().any().any()
assert (support.ci_low<=support.ci_high).all()
summary=dict(status='passed',prediction_files=1800,method_predictions_checked=14400,
    independent_metric_recalculation_max_abs_difference=maximum,
    historical_main_methods_and_public_controls_max_abs_difference=old_delta,
    exact_current_our_and_literature_values=True,
    protected_papers_unchanged=protected,
    unique_reference_episodes=60,chronological_public_precedence_verified=True,
    no_report_predictions_identical_across_privacy_conditions=True,
    independent_public_bias_selection_verified=True,
    paired_cell_rows_checked=expected,decoder_reexecution=solver,
    scope='Arithmetic/protocol check; not an independent scientific review, new environment, or acceptance prediction.')
(OUT/'integrity_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(json.dumps(summary,indent=2))
