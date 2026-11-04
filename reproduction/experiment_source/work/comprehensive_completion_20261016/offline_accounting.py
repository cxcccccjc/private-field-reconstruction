"""Account for actual offline work; these parallel timings are not speed benchmarks."""
from completion_env import *


def run():
    assert read(OUT/'cost/complete.json')['complete']
    rows=[]
    specs=[('New-channel model training and context preparation','channels/models','complete.json'),
           ('New-channel public candidate evaluation','channels/public','*.json'),
           ('Component public candidate evaluation','components/public','*.json'),
           ('Fallback public candidate evaluation','forecast_stress/public','*.json'),
           ('Extra-budget public candidate evaluation','public_extra','*.json')]
    for name,folder,pattern in specs:
        records=[read(p) for p in (OUT/folder).rglob(pattern)]
        vals=[float(z['seconds']) for z in records if 'seconds' in z]
        rows.append(dict(stage=name,completed_calls=len(records),timed_calls=len(vals),
                         calls_without_individual_duration=len(records)-len(vals),
                         sum_call_elapsed_seconds=sum(vals) if vals else None,
                         median_call_elapsed_seconds=float(np.median(vals)) if vals else None,
                         max_call_elapsed_seconds=max(vals) if vals else None,
                         scope='Recorded during concurrent research execution, not isolated timing; summed elapsed seconds are neither CPU time nor end-to-end wall time. Missing durations are not imputed.'))
    pd.DataFrame(rows).to_csv(OUT/'cost/offline_accounting.csv',index=False)
    save(OUT/'cost/offline_accounting.json',dict(stages=rows,
        excluded='Historical inherited policy-family search and original model training are not newly timed; selecting final weights from stored public predictions and loading data are not isolated here.',
        online_relation='Offline candidate evaluation is amortized over subsequent target episodes; the complete online benchmark does not contain these searches.'))
    print(pd.DataFrame(rows).drop(columns='scope').to_string(index=False))


if __name__=='__main__':run()
