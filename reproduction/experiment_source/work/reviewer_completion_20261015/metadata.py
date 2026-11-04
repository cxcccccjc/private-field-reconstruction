from supplement_runtime import *
from external_data import load

def run():
    rows=[]
    for key in read(OUT/'contract.json')['datasets']:
        dd=load(key);meta=read(OUT/f'external/data/{key}.json');test=meta['starts']['test']
        train=set(range(dd['te']));public=set(range(dd['te'],dd['ve']));target={x for s in test for x in range(s,s+8)}
        assert not (train&target or public&target)
        assert len(target)==8*len(test)
        dates=pd.to_datetime(dd['ts'],unit='s');td=dates[list(sorted(target))]
        rows.append(dict(dataset=key,valid_windows=len(dd['y']),train_windows=dd['te'],public_windows=dd['ve']-dd['te'],
            target_region_windows=len(dd['y'])-dd['ve'],public_error_episodes=meta['error_episodes'],public_selection_episodes=meta['public_episodes'],
            target_episodes=len(test),unique_target_windows=len(target),target_calendar_days=len(set(td.date)),
            target_first=str(td.min()),target_last=str(td.max()),cadence_seconds=float(dd['cadence']),
            training_mean=float(dd['mean'][0]),training_std=float(dd['std'][0]),
            no_train_or_calibration_target_overlap=True,nonoverlapping_target_episodes=True))
    dest=OUT/'external/analysis';dest.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(dest/'dataset_metadata.csv',index=False)
    src=pd.read_csv(OUT/'reused/native_matched_cases.csv')
    cnt=src.groupby(['scene','eps','method'],as_index=False).agg(rows=('block','size'),blocks=('block','nunique'),randomizations=('seed','nunique'))
    cnt.to_csv(OUT/'reused/native_counts.csv',index=False)
    print(pd.DataFrame(rows).drop(columns=['training_mean','training_std']).to_string(index=False))

if __name__=='__main__':run()
