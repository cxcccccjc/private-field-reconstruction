"""Sequential completion queue; no model or policy decisions are made here."""
from pathlib import Path
import os,sys,time,json,subprocess,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/reviewer_completion_20261015';WORK=Path(__file__).parent
STATE=OUT/'completion_queue.json'

def main():
    while len(list((OUT/'external').glob('target_worker_*.json')))<6 or len(list((OUT/'external').glob('gls_reselected_worker_*.json')))<3:
        time.sleep(20)
    state=json.loads(STATE.read_text()) if STATE.exists() else dict(completed=[])
    def step(name,command,cwd=ROOT):
        if name in state['completed']:return
        print('START',name,time.strftime('%H:%M:%S'),flush=True)
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(ROOT/x) for x in ['work/proposal/runtime','work/proposal/lp_runtime_v117','work/upgrade/runtime_portable','work/upgrade/runtime_real']))
        p=subprocess.run([sys.executable,'-X','utf8',*map(str,command)],cwd=cwd,env=env)
        if p.returncode:raise RuntimeError(name+' failed with '+str(p.returncode))
        state['completed'].append(name);STATE.write_text(json.dumps(state,indent=2),encoding='utf8')
        print('DONE',name,flush=True)
    step('external_statistics',[WORK/'analyze.py','external'])
    step('clipping_diagnostics',[WORK/'diagnose.py'])
    step('integrity_verification',[WORK/'verify.py','check'])
    step('source_bundle',[WORK/'package_sources.py'])
    rp=ROOT.parents[1]/'_reviewer_replay_20261015';rr=rp/'outputs/reviewer_completion_20261015'
    for key in ['air_italy','traffic_la','co2_room']:
        src=OUT/f'external/raw/{key}.zip';dst=rr/f'external/raw/{key}.zip';dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(src,dst)
    step('relocated_packet_replay',[rp/'work/reviewer_completion_20261015/replay.py'],rp)
    step('relocated_raw_replay',[rp/'work/reviewer_completion_20261015/replay_raw.py'],rp)
    for name in ['replay_result.json','raw_replay_result.json','raw_replay_metrics.csv']:
        shutil.copy2(rr/'reproduction'/name,OUT/'reproduction'/name)
    step('isolated_pipeline_timing',[WORK/'timing.py'])
    step('standalone_figures',[OUT/'report/figure_code/render_figures.py','all'])
    print('COMPLETION QUEUE FINISHED',flush=True)

if __name__=='__main__':main()
