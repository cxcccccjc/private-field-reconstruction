"""Evaluation-only lower bound: project the reference field onto a frozen box.

This is never an estimator, training input, selection criterion or prediction.
It quantifies error forced by the registered feasible set itself.
"""
from core import *

def run():
    for phase in ['external','fresh']:
        src=OLD/'external' if phase=='external' else OUT/'fresh/external'
        folder=OUT/'external' if phase=='external' else src
        rows=[]
        for path in sorted((src/'target_results').glob('*.json')):
            ca=read(path)['case'];key,se,rep,b,ep=ca
            inp=packet(src/'target_packets'/path.with_suffix('.npz').name);truth=packet(path.with_suffix('.npz'))['truth']
            lo,hi,_,_=envelope(inp);oracle=np.clip(truth,lo,hi)
            rows.append(dict(dataset=key,eps=ep,block=b,predictor=se,repetition=rep,**metrics(oracle,truth)))
        df=pd.DataFrame(rows);df.to_csv(folder/'analysis/envelope_oracle_cases.csv',index=False)
        means=df.groupby(['dataset','eps'],as_index=False)[['rmse','mse']].mean()
        means.to_csv(folder/'analysis/envelope_oracle_floor.csv',index=False)
        print(phase,means.to_string(index=False),flush=True)
    save(OUT/'envelope_floor_scope.json',dict(created_utc=stamp(),evaluation_only=True,no_policy_change=True,
        claim='Any feasible prediction has squared error at least that of projecting truth onto the same frozen box. Mean episode NRMSE preserves this inequality.',
        truth_never_passed_to_inference=True))

if __name__=='__main__':run()
