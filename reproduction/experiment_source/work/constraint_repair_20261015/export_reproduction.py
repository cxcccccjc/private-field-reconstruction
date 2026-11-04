from core import *
import shutil

def run():
    dest=OUT/'reproduce';dest.mkdir(exist_ok=True)
    tag='traffic_la_101_0_1_4.0';old=packet(OLD/f'external/target_results/{tag}.npz');new=packet(OUT/f'external/target/{tag}.npz')
    inp=packet(OLD/f'external/target_packets/{tag}.npz');dd=packet(OLD/'external/data/traffic_la.npz');lo,hi,_,_=envelope(inp)
    np.savez_compressed(dest/'diagnostic_inputs.npz',truth=old['truth'],Base=old['Base'],old=old['our'],new=new['our'],lo=lo,hi=hi,std=dd['std'],mean=dd['mean'])
    src=Path(__file__).with_name('present.py').read_text('utf8')
    shim='''from pathlib import Path
import json,numpy as np,pandas as pd
OUT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(Path(path).read_text('utf8'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
def packet(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
'''
    src=src.replace('from core import *',shim)
    a=src.index("    key='traffic_la_101_0_1_4.0';");b=src.index('    truth=old[',a)
    src=src[:a]+'''    z=packet(OUT/'reproduce/diagnostic_inputs.npz')
    old={'truth':z['truth'],'Base':z['Base'],'our':z['old']};new={'our':z['new']}
    std=float(z['std'][0]);mean=float(z['mean'][0]);lo,hi=z['lo'],z['hi']
    x=np.arange(64);fig,ax=hs.rowgrid(ncols=2,width=hs.DW,height=51,gap=18,legend_h=5,bottom=9)
'''+src[b:]
    src=src.replace("    shutil.copytree(OLD/'report/styles',REPORT/'styles',dirs_exist_ok=True)","")
    (dest/'plot_publication.py').write_text(src,encoding='utf8')
    shutil.copy2(Path(__file__).parent.parent/'reviewer_completion_20261015/house_style.py',dest/'house_style.py')
    shutil.copy2(Path(__file__).with_name('figure_contract.json'),dest/'figure_contract.json')
    (dest/'README.txt').write_text('Plot-only reproduction: install numpy, pandas, matplotlib, then run python reproduce/plot_publication.py from any directory. All figure/table input data are included in this package. This command does not train a model or require the old research workspace. Times New Roman fonts reproduce the retained typography; on systems without them, install equivalent licensed Times fonts.\nDecoder experiment reproduction uses work/constraint_repair_20261015 and the input/runtime manifest in the package.\n',encoding='utf8')
    print('PORTABLE FIGURE REPRODUCTION EXPORTED',flush=True)

if __name__=='__main__':run()
