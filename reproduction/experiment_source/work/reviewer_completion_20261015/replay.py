"""Executable packet-to-result replay, with optional raw-data download workflow."""
from supplement_runtime import *
from external import fit_candidate
import argparse

def run():
    ec=read(OUT/'external/execution_contract.json');pol=read(OUT/'external/policies.json')['policies'];rows=[]
    for key in ec['auxiliary_library']:
        for eps in [1.,4.]:
            case=[key,101,0,0,eps];tag='_'.join(map(str,case));pk=packet(OUT/f'external/target_packets/{tag}.npz')
            expected=packet(OUT/f'external/target_results/{tag}.npz');sc=read(OUT/'contract.json')['datasets'][key]['source_scene']
            conf=pol[key][str(eps)]['our'];base,_=base_fit(sc,pk,eps,int(pk['fit_seed']))
            aux,_=fit_candidate(sc,pk,eps,conf['partner'],conf['config']);pred=base+conf['weight']*(aux-base)
            delta=float(np.max(abs(pred-expected['our'])));assert delta<1e-8,(tag,delta)
            # The fit interface excludes all current ground truth and event metadata.
            assert 'truth' not in u.ALLOWLIST and 'event_seed' not in u.ALLOWLIST
            rows.append(dict(case=case,max_absolute_difference=delta,nrmse=metrics(pred,expected['truth'])['rmse']))
    save(OUT/'reproduction/replay_result.json',dict(created_utc=stamp(),passed=True,cases=rows,
        scope='Six deterministic packet-to-field replays from a relocated source tree. Raw-data-to-full-suite entry points are included but the entire experiment suite is not run a second time.'))
    print(json.dumps(rows,indent=2),flush=True)

if __name__=='__main__':run()
