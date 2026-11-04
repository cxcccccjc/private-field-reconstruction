"""Isolated, alternating-order timing for the selected anchor-only correction."""
from core import *
import gc,platform
DEST=OUT/'anchor_revision'

def run():
    rows=[]
    for key in ['air_italy','traffic_la','co2_room']:
        sc=read(OLD/'contract.json')['datasets'][key]['source_scene']
        for ep in [1.,4.]:
            pol=read(OUT/'external/policies.json')['policies'][key][str(ep)]['inherited']
            for b in [0,1]:
                inp=packet(OLD/f'external/target_packets/{key}_101_0_{b}_{ep}.npz')
                fit(inp,sc,ep,pol,strength=.25,hard=False)
                fit_candidate(sc,inp,ep,pol['partner'],pol['config'])
                for repeat in range(3):
                    for name in (['old_auxiliary','selected_auxiliary'] if repeat%2==0 else ['selected_auxiliary','old_auxiliary']):
                        gc.collect();start=time.perf_counter()
                        if name=='old_auxiliary':fit_candidate(sc,inp,ep,pol['partner'],pol['config'])
                        else:fit(inp,sc,ep,pol,strength=.25,hard=False)
                        rows.append(dict(dataset=key,eps=ep,block=b,repetition=repeat,method=name,seconds=time.perf_counter()-start))
            print('ANCHOR TIMED',key,ep,flush=True)
    df=pd.DataFrame(rows);df.to_csv(DEST/'timing_runs.csv',index=False)
    ag=df.groupby(['dataset','eps','method'],as_index=False).agg(median_seconds=('seconds','median'),mean_seconds=('seconds','mean'),p95_seconds=('seconds',lambda x:np.quantile(x,.95)))
    ag.to_csv(DEST/'timing_summary.csv',index=False)
    save(DEST/'timing_protocol.json',dict(cases=len(rows),single_process=True,numerical_threads=1,warmup=True,
        scope='Auxiliary decoding only, including inherited design and clock estimation. Base inference, uploads, and public training are excluded. No concurrent task-owned model workers.',
        extra_upload_bits=0,extra_private_events=0,additional_epsilon=0,platform=platform.platform(),processor=platform.processor()))
    print(ag.to_string(index=False),flush=True)

if __name__=='__main__':run()
