"""Paired temporal-block analysis for the predeclared C3 comparison."""
from pathlib import Path
import argparse, json, math, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--data-dir',type=Path,default=ROOT/'outputs/c3_matched_controls_20261016')
OUT=parser.parse_args().data_dir.resolve()
CT = json.loads((OUT / 'contract.json').read_text(encoding='utf8'))
SCENES, CONDS, METHODS = CT['scenes'], CT['conditions'], CT['methods']
EXTRA = CT['supplementary']
ALL = METHODS + EXTRA
REFS = METHODS[1:]
B = CT['inference']['bootstrap']
df = pd.read_csv(OUT / 'runs.csv', float_precision='round_trip')
blocks = pd.read_csv(OUT / 'block_metrics.csv', float_precision='round_trip')
means = pd.read_csv(OUT / 'cell_means.csv', float_precision='round_trip')


def indices(n, length, rng):
    starts = rng.integers(0, n, size=(B, math.ceil(n / length)))
    return ((starts[:, :, None] + np.arange(length)[None, None, :]) % n).reshape(B, -1)[:, :n]


def status(lo, hi):
    return 'supported_gain' if lo > 0 else ('supported_loss' if hi < 0 else 'unresolved')


def arrays(metric):
    result = {}
    for sc in SCENES:
        vv = blocks[blocks.scene == sc].pivot(index='block', columns=['condition', 'method'], values=metric).sort_index()
        vv = vv.reindex(columns=pd.MultiIndex.from_product([CONDS, ALL]))
        assert vv.shape == (20, 6 * len(ALL)) and not vv.isna().any().any()
        result[sc] = vv.to_numpy().reshape(20, 6, len(ALL))
    return result


cell_rows, scene_rows, overall_rows, sensitivity_rows = [], [], [], []
for metric in ['rmse', 'mae', 'mse', 'shape_rmse', 'increment_rmse']:
    xx = arrays(metric)
    for length in ([4, 1, 2, 8] if metric == 'rmse' else [4]):
        rng = np.random.default_rng(CT['inference']['seed'] + length)
        gains, effect, boots, rawmeans = [], [], [], []
        for sc in SCENES:
            x = xx[sc]
            mu = x.mean(0)
            ix = indices(20, length, rng)
            bm = x[ix].mean(1)
            rawmeans.append(mu)
            boots.append(bm)
            gains.append(100 * (1 - mu[:, 0, None] / mu[:, 1:]))
            effect.append(100 * (1 - bm[:, :, 0, None] / bm[:, :, 1:]))
        point = np.stack(gains)  # scene x condition x seven controls
        boot = np.stack(effect, axis=1)  # bootstrap x scene x condition x seven controls
        low, high = np.quantile(boot, [.025, .975], axis=0)
        # Approximate familywise bands for the 90 primary contrasts only.
        primary = boot[..., :len(REFS)]
        center = point[..., :len(REFS)]
        se = primary.std(axis=0, ddof=1)
        zz = np.divide(primary - center[None], se[None], out=np.zeros_like(primary), where=se[None] > 1e-14)
        critical = float(np.quantile(abs(zz).reshape(B, -1).max(1), .95))
        for s, sc in enumerate(SCENES):
            x = xx[sc]
            for w, condition in enumerate(CONDS):
                for j, ref in enumerate(ALL[1:]):
                    a, b = x[:, w, 0], x[:, w, j + 1]
                    block_gain = 100 * (1 - a / np.maximum(b, 1e-15))
                    row = dict(scene=sc, condition=condition, metric=metric, reference=ref,
                               block_length=length, blocks=20, report_executions=100,
                               our_mean=rawmeans[s][w, 0], reference_mean=rawmeans[s][w, j+1],
                               absolute_error_reduction=float((b-a).mean()),
                               reduction_pct=float(point[s,w,j]), ci_low=float(low[s,w,j]), ci_high=float(high[s,w,j]),
                               pointwise_status=status(low[s,w,j], high[s,w,j]),
                               block_wins=int((a < b - 1e-12).sum()), block_losses=int((a > b + 1e-12).sum()),
                               median_block_gain_pct=float(np.median(block_gain)),
                               blocks_worse_by_5pct=int((block_gain < -5.).sum()),
                               blocks_better_by_2pct=int((block_gain > 2.).sum()))
                    if j < len(REFS):
                        sl, sh = point[s,w,j] - critical * se[s,w,j], point[s,w,j] + critical * se[s,w,j]
                        row.update(simultaneous_low=float(sl), simultaneous_high=float(sh),
                                   simultaneous_status=status(sl, sh), simultaneous_family=90,
                                   simultaneous_critical=critical)
                    if length == 4:
                        cell_rows.append(row)
                    if metric == 'rmse':
                        sensitivity_rows.append(row)
            # Scene averages preserve each condition's equal weight.
            a, b = rawmeans[s][:, 0].mean(), rawmeans[s][:, 1:].mean(0)
            bg = 100 * (1 - boots[s][:,:,0].mean(1)[:,None] / boots[s][:,:,1:].mean(1))
            pl, ph = np.quantile(bg, [.025,.975], axis=0)
            for j, ref in enumerate(ALL[1:]):
                if length == 4:
                    scene_rows.append(dict(scene=sc, metric=metric, reference=ref,
                        our_mean=float(a), reference_mean=float(b[j]),
                        reduction_pct=float(100*(1-a/b[j])), ci_low=float(pl[j]), ci_high=float(ph[j]),
                        pointwise_status=status(pl[j],ph[j]), block_length=length,
                        equal_cell_mean_gain_pct=float(point[s,:,j].mean()),
                        cells_with_lower_mean=int((point[s,:,j]>0).sum())))
        macro = boot.mean(axis=(1,2))
        ml, mh = np.quantile(macro,[.025,.975],axis=0)
        for j, ref in enumerate(ALL[1:]):
            overall_rows.append(dict(metric=metric, reference=ref, block_length=length,
                equal_cell_mean_gain_pct=float(point[:,:,j].mean()),ci_low=float(ml[j]),ci_high=float(mh[j]),
                pointwise_status=status(ml[j],mh[j]),cells_with_lower_mean=int((point[:,:,j]>0).sum()),
                cells_pointwise_positive=int((low[:,:,j]>0).sum()),cells_pointwise_negative=int((high[:,:,j]<0).sum()),
                cells_simultaneously_positive=int(((center-critical*se)[:,:,j]>0).sum()) if j<len(REFS) else None,
                cells_simultaneously_negative=int(((center+critical*se)[:,:,j]<0).sum()) if j<len(REFS) else None))
        print('BOOTSTRAP', metric, 'L=',length, 'done', flush=True)

cells = pd.DataFrame(cell_rows)
scenes = pd.DataFrame(scene_rows)
overall = pd.DataFrame(overall_rows)
sensitivity = pd.DataFrame(sensitivity_rows)
cells.to_csv(OUT/'paired_cells.csv', index=False)
scenes.to_csv(OUT/'paired_scenes.csv', index=False)
overall.to_csv(OUT/'paired_overall.csv', index=False)
sensitivity.to_csv(OUT/'paired_blocklength_sensitivity.csv', index=False)

tail_rows=[]
for key, sub in blocks.groupby(['scene','condition','epsilon','method']):
    x=sub.rmse.to_numpy()
    tail_rows.append(dict(zip(['scene','condition','epsilon','method'],key),
        mean_episode_nrmse=float(x.mean()),p90_block_nrmse=float(np.quantile(x,.9)),
        worst_block_nrmse=float(x.max()),top10_block_nrmse=float(np.sort(x)[-2:].mean()),
        pooled_mse=float(sub.mse.mean()),pooled_nrmse=float(np.sqrt(sub.mse.mean()))))
pd.DataFrame(tail_rows).to_csv(OUT/'risk_summary.csv',index=False)

primary=cells[(cells.metric=='rmse')&cells.reference.isin(REFS)]
robust=sensitivity[sensitivity.reference.isin(REFS)].groupby(['scene','condition','reference']).agg(
    all_lengths_positive=('ci_low',lambda x:bool((x>0).all())),
    all_lengths_negative=('ci_high',lambda x:bool((x<0).all())),
    smallest_lower=('ci_low','min'),largest_upper=('ci_high','max')).reset_index()
robust.to_csv(OUT/'nrmse_support_sensitivity.csv',index=False)
nr=means[means.method.isin(METHODS)].pivot(index=['scene','condition'],columns='method',values='rmse')
best=nr.drop(columns='our').idxmin(axis=1)
best_rows=[]
for (sc,co),ref in best.items():
    row=primary[(primary.scene==sc)&(primary.condition==co)&(primary.reference==ref)].iloc[0]
    best_rows.append(dict(scene=sc,condition=co,lowest_mean_reference=ref,our=float(nr.loc[(sc,co),'our']),
        reference=float(nr.loc[(sc,co),ref]),reduction_pct=float(row.reduction_pct),
        pairwise_ci_low=float(row.ci_low),pairwise_ci_high=float(row.ci_high),
        simultaneous_low=float(row.simultaneous_low),simultaneous_high=float(row.simultaneous_high),
        note='Reference identity is descriptive, selected after evaluation; it is not a deployed oracle policy. Simultaneous bands cover all 90 planned contrasts.'))
pd.DataFrame(best_rows).to_csv(OUT/'best_reference_diagnostic.csv',index=False)

report=dict(
    cases=1800, temporal_blocks_per_scene=20, total_reference_episodes=60, primary_methods=METHODS,
    nrmse_best_cells=int((nr.our<=nr.drop(columns='our').min(axis=1)+1e-12).sum()),
    complete_primary_coverage=bool(len(nr)==18 and not nr.isna().any().any()),
    scene_summary=scenes[(scenes.metric=='rmse')&scenes.reference.isin(REFS)].to_dict(orient='records'),
    overall=overall[(overall.metric=='rmse')&(overall.block_length==4)&overall.reference.isin(REFS)].to_dict(orient='records'),
    support_robust_to_lengths=robust.groupby('reference')[['all_lengths_positive','all_lengths_negative']].sum().to_dict(),
    interpretation='Conditional descriptive inference on previously developed sources, paired by reference episodes. Mean wins, pointwise intervals, and simultaneous bands are distinct. No private truth used in public policy selection.')
(OUT/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
print('\nSCENE MEANS')
print(means[means.method.isin(METHODS)].groupby(['scene','method']).rmse.mean().unstack().reindex(SCENES)[METHODS].round(6).to_string())
print('\nPRIMARY NRMSE SUMMARY')
print(overall[(overall.metric=='rmse')&(overall.block_length==4)&overall.reference.isin(REFS)].to_string(index=False))
print('LOWEST MEAN',report['nrmse_best_cells'],'/18')
