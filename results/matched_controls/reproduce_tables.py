"""Portable verification from bundled prediction arrays; no torch or data archive.

Run: python reproduce_tables.py [--directory PATH]
Writes freshly computed metrics and tables to reproduced_tables/.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    out=ap.parse_args().directory.resolve()
    contract=json.loads((out/'contract.json').read_text(encoding='utf8'))
    normalization=json.loads((out/'public_normalization.json').read_text(encoding='utf8'))
    methods=contract['methods']+contract['supplementary']
    meta=pd.read_csv(out/'execution_manifest.csv')
    rows=[]
    for r in meta.itertuples(index=False):
        with np.load(out/'predictions'/f'{r.case}.npz',allow_pickle=False) as z:
            truth=z['truth'];std=np.asarray(normalization[r.scene]['std'])
            for method in methods:
                error=z[method]-truth
                rows.append(dict(case=r.case,scene=r.scene,condition=r.condition,epsilon=r.epsilon,
                    block=r.block,start=r.start,report_seed=r.report_seed,predictor_seed=r.predictor_seed,method=method,
                    rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),mse=float(np.mean(error**2)),
                    shape_rmse=float(np.sqrt(np.mean((error-error.mean(-1,keepdims=True))**2))),
                    increment_rmse=float(np.sqrt(np.mean(np.diff(error,axis=-1)**2))),
                    p95=float(np.quantile(abs(error),.95)),maximum=float(abs(error).max()),
                    physical_rmse=float(np.sqrt(np.mean((error*std[:,None,None])**2)))))
    fresh=pd.DataFrame(rows)
    metrics=['rmse','mae','mse','shape_rmse','increment_rmse','p95','maximum','physical_rmse']
    original=pd.read_csv(out/'runs.csv',float_precision='round_trip').set_index(['case','method'])
    check=fresh.set_index(['case','method']).reindex(original.index)
    delta=float(np.max(abs(check[metrics]-original[metrics]).to_numpy()))
    assert delta<1e-12,delta
    destination=out/'reproduced_tables';destination.mkdir(exist_ok=True)
    fresh.to_csv(destination/'runs.csv',index=False)
    keys=['scene','condition','epsilon','method']
    for name,group in [('cell_means',keys),('block_metrics',keys+['block','start'])]:
        table=fresh.groupby(group,as_index=False)[metrics].mean()
        old=pd.read_csv(out/(name+'.csv'),float_precision='round_trip').set_index(group)
        new=table.set_index(group).reindex(old.index)
        assert np.max(abs(new[metrics]-old[metrics]).to_numpy())<1e-12
        table.to_csv(destination/(name+'.csv'),index=False)
    summary=dict(verified=True,execution_cases=len(meta),method_outputs=len(rows),max_abs_metric_difference=delta,
                 original_project_required=False,torch_required=False,
                 scope='Recomputes complete metrics and tables from bundled predictions; does not retrain neural models or regenerate private reports.')
    (destination/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
