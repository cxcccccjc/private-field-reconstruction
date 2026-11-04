"""Numeric and version audit; scientific conclusions are not inferred from a pass."""
from completion_env import *
import argparse
def run():
    errors=[];checked=0;max_delta=0.;files=[];objective_checks=[];source_checks=0;author_source_checks=0;physical_checks=0
    scale_cache={}
    def scales(z,folder):
        if 'job' in z:
            src=packet(ROOT/z['job']['packet'])
            return src.get('std',r.bounds(z['job']['scene']).get('std'))
        if folder==OUT/'channels/target':
            key=z['case'][0]
            if key not in scale_cache:scale_cache[key]=packet(OUT/f'channels/data/{key}.npz')['std']
            return scale_cache[key]
        sc=z.get('scene',z['case'][0])
        if sc not in scale_cache:scale_cache[sc]=p.scene_data(sc)['std']
        return scale_cache[sc]
    def diagnostic_walk(z,path):
        if isinstance(z,dict):
            if 'initial_min_objective' in z and 'objective' in z:
                gap=float(z['objective']-z['initial_min_objective']);tol=1e-8*max(1,abs(z['initial_min_objective']))
                objective_checks.append(dict(source=path,gap=gap,normalized_gradient=z.get('normalized_gradient')))
                if gap>tol:errors.append(dict(objective_safeguard=path,gap=gap))
            for v in z.values():diagnostic_walk(v,path)
        elif isinstance(z,list):
            for v in z:diagnostic_walk(v,path)
    folders=[OUT/'replay'/x for x in read(OUT/'replay_contract.json')['counts']]
    folders += [OUT/'components/target',OUT/'native_controls',OUT/'channels/target',OUT/'forecast_stress/target']
    for folder in folders:
        for jp in folder.glob('*.json'):
            z=read(jp);v=packet(jp.with_suffix('.npz'));truth=v['truth']
            diagnostic_walk(z.get('diagnostics',{}),str(jp.relative_to(OUT)))
            if 'packet_sha' in z:
                source_checks+=1
                if sha(ROOT/z['job']['packet'])!=z['packet_sha']:errors.append(dict(changed_packet=str(jp)))
            for name,ref in z.get('author_sources',{}).items():
                author_source_checks+=1
                source=ROOT/ref['file']
                if sha(source)!=ref['sha']:errors.append(dict(changed_author_prediction=str(source)))
                if not np.array_equal(packet(source)['prediction'],v[name]):errors.append(dict(author_prediction_mismatch=str(jp),method=name))
            std=scales(z,folder) if any('physical_rmse' in met for met in z['metrics'].values()) else None
            for method,stored in z['metrics'].items():
                vv=v[method];assert np.isfinite(vv).all(),jp
                actual=metrics(vv,truth,std)
                physical_checks+=int('physical_rmse' in actual and 'physical_rmse' in stored)
                delta=max(abs(actual[k]-stored[k]) for k in actual if k in stored);max_delta=max(delta,max_delta)
                if delta>1e-10:errors.append(dict(file=str(jp),method=method,delta=delta))
                checked+=1
            files.append(str(jp.relative_to(OUT)))
    for jp in (OUT/'adaptive/target').glob('*.json'):
        z=read(jp);v=packet(jp.with_suffix('.npz'))
        for direction,met in z['metrics'].items():
            for method,stored in met.items():
                actual=metrics(v[direction+'_'+method],v['truth'],scales(z,OUT/'adaptive/target'));physical_checks+=int('physical_rmse' in stored)
                actual['target_query_rmse']=float(np.sqrt(np.mean((v[direction+'_'+method][:,:,6]-v['truth'][:,:,6])**2)))
                delta=max(abs(actual[k]-stored[k]) for k in actual if k in stored)
                max_delta=max(max_delta,delta);checked+=1
                if delta>1e-10:errors.append(dict(file=str(jp),method=method,delta=delta))
    workers=[]
    for jp in (OUT/'workers').glob('*.json'):
        z=read(jp)
        if not z['complete'] or z['errors']:errors.append(dict(worker=jp.name,errors=z['errors']))
        workers.append(jp.name)
    contracts={'replay':len(read(OUT/'replay_contract.json')['jobs']),
               'native_controls':120,'components/target':len(read(OUT/'components/contract.json')['test_cases']),
               'forecast_stress/target':len(read(OUT/'forecast_stress/contract.json')['jobs']),
               'adaptive/target':len(read(OUT/'adaptive/contract.json')['cases'])}
    import channel_validation as ch
    contracts['channels/target']=len(ch.targets());counts={}
    for lane,n in contracts.items():
        found=len(list((OUT/lane).rglob('*.json')));counts[lane]=dict(expected=n,actual=found)
        if n!=found:errors.append(dict(lane=lane,expected=n,actual=found))
    public_counts={'public_extra':96,'components/public':288,'forecast_stress/public':96,'channels/public':len(ch.public_cases())}
    for lane,n in public_counts.items():
        found=len(list((OUT/lane).glob('*.json')));counts[lane]=dict(expected=n,actual=found)
        if n!=found:errors.append(dict(lane=lane,expected=n,actual=found))
    archive=fingerprint(rt.PAPER)==read(OUT/'replay_contract.json')['preserved']
    if not archive:errors.append('Preserved manuscript changed')
    reg=read(OUT/'channels/contract.json');channel_checks=[]
    for key in reg['sources']:
        d=read(OUT/f'channels/data/{key}.json');pk=packet(OUT/f'channels/data/{key}.npz');st=d['starts'];spans=[set(range(x-8,x+8)) for x in st['target']]
        assert all(not(a&b) for i,a in enumerate(spans) for b in spans[i+1:])
        assert max(x+7 for x in st['public'])<min(x-8 for x in st['target'])
        raw_equal=sha(ROOT/reg['sources'][key]['raw'])==reg['raw_hashes'][key]
        if not raw_equal:errors.append(dict(changed_raw_source=key))
        channel_checks.append(dict(source=key,target_blocks=len(spans),public_blocks=len(st['public']),target_history_disjoint=True,public_precedes_target=True,raw_hash_equal=raw_equal))
    pd.DataFrame(objective_checks).to_csv(OUT/'analysis/objective_safeguards.csv',index=False)
    result=dict(time=stamp(),numeric_predictions_checked=checked,physical_rmse_checked=physical_checks,max_metric_delta=max_delta,expected_counts=counts,workers=len(workers),archive_unchanged=archive,source_packets_checked=source_checks,author_predictions_checked=author_source_checks,objective_checks=len(objective_checks),
        unused_channel_checks=channel_checks,no_new_environment_claim=True,errors=errors,pass_numeric_and_version_checks=not errors,
        scope='This audit checks counts, predictions, split chronology, numbers and source preservation. It is not an independent paper review, global optimizer guarantee, or proof of external generalization.')
    save(OUT/'audit/numeric_and_version.json',result);print(json.dumps(result,ensure_ascii=False,indent=2));assert not errors
if __name__=='__main__':run()
