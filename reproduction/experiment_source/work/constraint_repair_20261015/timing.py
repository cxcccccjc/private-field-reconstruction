from core import *
import gc

def run():
    assert (OUT/'fresh_complete.json').exists(), 'Run after heavy experiment workers finish'
    rows=[]
    for key in ['air_italy','traffic_la','co2_room']:
        sc=read(OLD/'contract.json')['datasets'][key]['source_scene']
        for ep in [1.,4.]:
            pol=read(OUT/'external/policies.json')['policies'][key][str(ep)]
            for b in [0,1]:
                ca=f'{key}_101_0_{b}_{ep}';inp=packet(OLD/f'external/target_packets/{ca}.npz')
                # One warm-up per implementation and input. No overlap with model-training workers.
                fit(inp,sc,ep,pol['inherited'])
                fit_candidate(sc,inp,ep,pol['inherited']['partner'],pol['inherited']['config'])
                for repeat in range(3):
                    order=['original','repaired'] if repeat%2==0 else ['repaired','original']
                    for name in order:
                        gc.collect();start=time.perf_counter()
                        if name=='original':pred,diag=fit_candidate(sc,inp,ep,pol['inherited']['partner'],pol['inherited']['config'])
                        else:pred,diag=fit(inp,sc,ep,pol['inherited'])
                        elapsed=time.perf_counter()-start
                        rows.append(dict(dataset=key,eps=ep,block=b,repetition=repeat,method=name,seconds=elapsed))
            print('TIMED',key,ep,flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'timing_runs.csv',index=False)
    ag=df.groupby(['dataset','eps','method'],as_index=False).agg(median_seconds=('seconds','median'),mean_seconds=('seconds','mean'),p95_seconds=('seconds',lambda x:np.quantile(x,.95)))
    ag.to_csv(OUT/'timing_summary.csv',index=False)
    save(OUT/'timing_protocol.json',dict(cases=len(rows),single_process=True,numerical_threads=1,warmup=True,
        scope='Auxiliary decoding only, including public-envelope construction, design and clock estimation. Base inference, uploads and public training are unchanged and excluded.',
        extra_upload_bits=0,extra_private_events=0,additional_epsilon=0,os=s.sys.platform,python=s.sys.version))
    print(ag.to_string(index=False))

if __name__=='__main__':run()
