"""Select the local model upgrade from completed public validation only."""
from round_common import *
from data_and_prior import scene_data

def main():
    output={}
    for scene in ['beijing','metro','occupancy']:
        probe=json.loads((ROOT/'results'/('public_probe_'+scene)/'chosen.json').read_text())
        rows=[]
        for chunk in range(2):
            out=ROOT/'results'/f'validation_{scene}_{chunk}'
            run=json.loads((out/'run.json').read_text())
            assert run['source_unchanged']
            with (out/'metrics.csv').open(newline='') as f: rows.extend(list(csv.DictReader(f)))
        old={(r['seed'],r['block'],r['world']):float(r['rmse']) for r in rows if r['method']=='old'}
        new={(r['seed'],r['block'],r['world']):float(r['rmse']) for r in rows if r['method']=='candidate'}
        gains={}
        if new:
            assert new.keys()==old.keys()
            for w in range(6):
                keys=[k for k in old if int(k[2])==w]
                gains[str(w)]=1-np.mean([new[k] for k in keys])/np.mean([old[k] for k in keys])
            overall=1-np.mean(list(new.values()))/np.mean(list(old.values()))
            passed=overall>=.10 and min(gains.values())>=-.05
        else:overall=0.;passed=False
        d=scene_data(scene)
        output[scene]=dict(config=probe['config'] if passed else None,
              public_validation_gain=overall,regime_gains=gains,accepted=passed,
              rule='>=10% overall mean RMSE improvement and no declared public axis worse by >5%; otherwise keep previous',
              public_cases=len(old),source_probe=probe['config'],
              physical_lo=d['lo'],physical_hi=d['hi'])
    save_json(ROOT/'frozen_model.json',dict(output))
    save_json(ROOT/'model_freeze_manifest.json',dict(frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),
              model_sha256=digest(ROOT/'frozen_model.json'),test_split_sha256=digest(ROOT/'test_split_lock.json'),
              current_sources=source_hashes(),no_test_truth=True))
    print(json.dumps(output,default=serial,ensure_ascii=False))

if __name__=='__main__':main()
