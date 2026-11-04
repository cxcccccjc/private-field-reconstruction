"""Independent scalar recomputation from raw snapshots and saved block draws."""
from pathlib import Path
from collections import defaultdict
import csv, json, math
import numpy as np

OUT=Path(__file__).resolve().parent
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

raw=rows(OUT/'source_main_metrics.csv')+rows(OUT/'source_additional_ue_metrics.csv')
lookup={(r['scene'],int(r['block']),int(r['world']),int(r['seed']),r['method']):float(r['rmse']) for r in raw}
assert len(lookup)==27000
summary=rows(OUT/'paired_gain_summary.csv')
draws=np.load(OUT/'resample_block_indices.npz',allow_pickle=False)
seeds=[101,211,307,401,503]
max_mean_error=max_point_error=max_ci_error=0.
checks=[]
def percentile(values,q):
    ordered=sorted(values);position=(len(ordered)-1)*q
    lower=math.floor(position);upper=math.ceil(position);fraction=position-lower
    return ordered[lower]*(1-fraction)+ordered[upper]*fraction

for item in summary:
    scene=item['scene'];scope=item['scope'];base=item['fixed_comparator']
    worlds=list(range(6)) if scope=='six_regime_summary' else [3]
    arrays={}
    for method in ['our',base]:
        arrays[method]=[math.fsum(math.fsum(lookup[(scene,b,w,z,method)] for z in seeds)/5
                         for w in worlds)/len(worlds) for b in range(20)]
    max_mean_error=max(max_mean_error,
                      abs(math.fsum(arrays['our'])/20-float(item['ours_mean_nrmse'])),
                      abs(math.fsum(arrays[base])/20-float(item['comparator_mean_nrmse'])))
    point=100*(1-math.fsum(arrays['our'])/math.fsum(arrays[base]))
    max_point_error=max(max_point_error,abs(point-float(item['relative_gain_percent'])))
    indices=draws[scene]
    assert indices.shape==(10000,20) and int(indices.min())==0 and int(indices.max())==19
    boot=[]
    for draw in indices:
        numerator=math.fsum(arrays['our'][int(b)] for b in draw)
        denominator=math.fsum(arrays[base][int(b)] for b in draw)
        boot.append(100*(1-numerator/denominator))
    ci=[percentile(boot,.025),percentile(boot,.975)]
    max_ci_error=max(max_ci_error,abs(ci[0]-float(item['paired_ci95_low_percent'])),
                     abs(ci[1]-float(item['paired_ci95_high_percent'])))
    checks.append({'scene':scene,'scope':scope,'independent_gain_percent':point,
                   'independent_paired_ci95_percent':ci})
assert max_mean_error<1e-12 and max_point_error<1e-10 and max_ci_error<1e-10
report={'passed':True,'raw_rows':len(raw),'unique_case_keys':len(lookup),
        'statistics_checked':len(checks),'resamples_per_statistic':10000,
        'recomputation':'math.fsum per raw seed/regime/block; scalar paired ratios; independently sorted linear percentiles',
        'maximum_mean_difference':max_mean_error,'maximum_gain_difference_percent':max_point_error,
        'maximum_interval_endpoint_difference_percent':max_ci_error,'checks':checks}
(OUT/'independent_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
