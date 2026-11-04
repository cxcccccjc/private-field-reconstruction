from followup_common import *
import argparse, ast, ctypes, platform, statistics, gc
import pandas as pd
source=ROOT/'work/next_round/cost/server_scaling.py'
tree=ast.parse(source.read_text(encoding='utf-8'));nodes=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in ['other_python_pids','process_memory']]
env=dict(os=os,ctypes=ctypes,np=np);exec(compile(ast.Module(body=nodes,type_ignores=[]),'read_only_process_helpers','exec'),env)
def register():
    assert not (OUT/'cost/contract.json').exists()
    cases=[dict(scene=sc,world=wi,prefix=8,panel='anchor') for sc in r.SCENES for wi in [0,3]]
    cases += [dict(scene='metro',world=wi,prefix=T,panel='scaling') for wi in [0,1,2] for T in [1,4,8] if not(wi==0 and T==8)]
    save(OUT/'cost/contract.json',dict(created_utc=stamp(),cases=cases,repetitions=5,warmups=1,threads=1,
        methods=['original','auxiliary','fusion_arithmetic','Scalar-D10','GLS'],
        timing='Own process only; refuse timing while another Python process exists. Sequential randomized method order per repeat; identical fixed packet and public policy. All data/scene loading outside timer.',
        memory='Process working set and lifetime peak, includes Python/Torch/library overhead; not an isolated tensor allocation estimate.',
        offline='One representative public packet per scene/budget: all seven frozen partner fits. Training and source hyperparameter search inherited; no added neural training for fusion.',
        phone_model='Declared link calculation, not phone measurement: IPv4+UDP28B,authentication16B,metadata12B per frame. D10 report packed into1 byte; public8float32 center+one radius=36B. No retransmission/ACK/radio tail. Link rates0.1/1/10Mbps; radio active powers0.5/1/2W.',
        equality='Original and fusion have identical client operations, payload and broadcasts; incremental private communication and epsilon are exactly zero.',source_sha=r.sha(__file__)))
    print('COST REGISTERED',len(cases),flush=True)
def run():
    cfg=read(OUT/'cost/contract.json');other=env['other_python_pids']();assert not other,('Other Python workers still running',other)
    pol=frozen()['policies'];ctrl=read(ROOT/'outputs/strong_controls_public_pair_20261015/contract.json')['policies'];rows=[];offline=[]
    save(OUT/'cost/execution.json',dict(started_utc=stamp(),other_python_processes=other,platform=platform.platform(),logical_processors=os.cpu_count(),torch_threads=p.torch.get_num_threads(),pid=os.getpid()))
    from calibrate import configurations,fit_candidate
    for ci,case in enumerate(cfg['cases']):
        sc=case['scene'];wi=case['world'];T=case['prefix'];pk=packet(HOUR/f'packets/{sc}_101_0_0_{wi}.npz');eps=float(frozen()['worlds'][wi]['eps']);dd=r.bounds(sc)
        for k in ['counts','mu','rad','centers','pvar']:pk[k]=pk[k][:,:T].copy()
        pk['errors']=pk['errors'][:,:,:T].copy();inp={k:pk[k] for k in u.ALLOWLIST};policy=pol[sc][str(eps)]
        def original():
            pred,diag=p.fitted_model(sc,*[pk[k] for k in ['counts','mu','rad','centers','ng','pvar']],eps,list(pk['views']),pk['errors'],p.MODEL,alpha=0.,seed=101,steps=160)
            return np.clip(pred,dd['lo'][:,None,None],dd['hi'][:,None,None])
        def auxiliary():return r.fit_aux(inp,eps,policy)[0]
        orig=original();aux=auxiliary();control_input={k:pk[k] for k in u.ALLOWLIST+['pvar']}
        funs={'original':original,'auxiliary':auxiliary,'fusion_arithmetic':lambda:orig+policy['weight']*(aux-orig),
              'Scalar-D10':lambda:d.c.scalar(control_input,eps,ctrl[sc][str(eps)]['Scalar-D10'],'Scalar-D10')[0],
              'GLS':lambda:d.c.gls(sc,control_input,eps,ctrl[sc][str(eps)]['GLS'])[0]}
        for fn in funs.values():fn()
        for rep in range(cfg['repetitions']):
            order=np.random.default_rng(2026101521+ci*31+rep).permutation(list(funs))
            for name in order:
                before=env['process_memory']();start=time.perf_counter();pred=funs[name]();elapsed=time.perf_counter()-start;after=env['process_memory']()
                rows.append(dict(**case,eps=eps,N=int(pk['ng'].sum()),repeat=rep,method=name,seconds=elapsed,working_set_before=before['working_set_bytes'],working_set_after=after['working_set_bytes'],process_lifetime_peak=after['process_lifetime_peak_working_set_bytes']))
        print('COST',ci,len(cfg['cases']),sc,wi,T,flush=True)
    for sc in r.SCENES:
        for eps in [1.,4.]:
            pk=packet(r.x.src('public',[sc,211,0,eps]));settings=configurations(sc,eps)
            for name,cf in settings.items():
                pred,diag=fit_candidate(sc,{k:pk[k] for k in u.ALLOWLIST+['pvar']},eps,name,cf)
                offline.append(dict(scene=sc,eps=eps,partner=name,seconds=diag['seconds'],windows=int(np.prod(pred.shape[:-1]))))
    out=OUT/'cost';df=pd.DataFrame(rows);df.to_csv(out/'isolated_case_times.csv',index=False)
    summary=df.groupby(['scene','world','prefix','panel','eps','N','method']).agg(median_seconds=('seconds','median'),min_seconds=('seconds','min'),max_seconds=('seconds','max'),peak_process_bytes=('process_lifetime_peak','max')).reset_index()
    summary.to_csv(out/'isolated_summary.csv',index=False);pd.DataFrame(offline).to_csv(out/'public_candidate_timing.csv',index=False)
    comm=[]
    for N in [512,1024,2048,4096]:
        for rate in [.1,1.,10.]:
            for power in [.5,1.,2.]:
                up=1+28+16+12;down=36+28+16+12;bits=8*(up+down);sec=bits/(rate*1e6)
                for method in ['original','our']:
                    comm.append(dict(N=N,rate_Mbps=rate,active_power_W=power,method=method,logical_report_bits=4,uplink_bytes_per_client=up,downlink_bytes_per_client=down,
                        active_link_seconds_per_client=sec,active_radio_energy_joules=power*sec,server_total_bytes=N*(up+down),real_phone_measurement=False))
    pd.DataFrame(comm).to_csv(out/'declared_phone_link_simulation.csv',index=False)
    save(out/'complete.json',dict(complete=True,created_utc=stamp(),timing_rows=len(rows),candidate_timing_rows=len(offline),phone_scenarios=len(comm)//2,
        simulation_original_new_exact=True,additional_neural_training=0,additional_private_releases=0,incremental_client_message_bytes=0,
        after_other_python_processes=env['other_python_pids']()))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');a=ap.parse_args()
    if a.mode=='register':register()
    else:run()
