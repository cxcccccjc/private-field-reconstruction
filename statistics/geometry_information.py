"""Exact local Fisher comparison, not an additional sensor-accuracy experiment.
Uniform known clock rho=.6, common unit radius, flat field at the encoder center.
All hypothetical mechanisms spend one complete-event epsilon per registered device.
No report, target field, or selected model parameter is changed by this analysis.
"""
from pathlib import Path
import sys,csv,json
BASE=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(BASE/'work/upgrade/runtime_portable'),str(BASE/'work/upgrade/runtime_real')]
import numpy as np
OUT=Path(__file__).resolve().parent
GRID=np.linspace(0,1,8)
CUTS=[np.array([0,.25,.5,.75,1]),np.array([0,.125,.375,.625,1])]
FINE=np.unique(np.r_[CUTS[0],CUTS[1]])
U=np.linalg.qr(np.polynomial.legendre.legvander(2*GRID-1,7))[0]
rho=.6;N=2048
def hats(points):
    j=np.minimum(6,np.maximum(0,np.searchsorted(GRID,points)-1))
    a=(points-GRID[j])/(GRID[j+1]-GRID[j]);out=np.zeros((len(points),8))
    out[np.arange(len(points)),j]=1-a;out[np.arange(len(points)),j+1]=a
    return out
def integrated_design(cuts):
    rows=[]
    x,w=np.polynomial.legendre.leggauss(3)
    for left,right in zip(cuts[:-1],cuts[1:]):
        inner=np.r_[left,GRID[(GRID>left)&(GRID<right)],right]
        row=np.zeros(8)
        for a,b in zip(inner[:-1],inner[1:]):
            pts=a+(x+1)*(b-a)/2
            row+=rho*(w*(b-a)/2)@hats(pts)
        rows.append(row)
    return np.array(rows)
H0=integrated_design(CUTS[0]);H1=integrated_design(CUTS[1]);HF=integrated_design(FINE)
methods={'complement_D10':[(H0,1023/N,10),(H1,1025/N,10)],
         'single_P0_D10':[(H0,1.,10)],'single_P1_D10':[(H1,1.,10)],
         'direct_D16':[(HF,1.,16)]}
rows=[];matrices={}
for eps in [.5,1.,2.,4.]:
    for rank in [1,2,4,7]:
        for name,groups in methods.items():
            I=np.zeros((rank,rank))
            for H,share,D in groups:
                q=1/(np.exp(eps)+D-1);lam=(np.exp(eps)-1)/(np.exp(eps)+D-1)
                M=H.sum(1);A=H@U[:,:rank]
                I+=N*share*lam**2*(A.T/(2*q+lam*M))@A
            eig=np.linalg.eigvalsh(I);erank=int(np.linalg.matrix_rank(I,tol=eig[-1]*1e-10))
            v=float(np.trace(np.linalg.inv(I))/8) if erank==rank else None
            rows.append(dict(eps=eps,nodal_rank=rank,method=name,fisher_rank=erank,
                 local_unbiased_query_mse_lower_bound=v,
                 root_bound=None if v is None else float(np.sqrt(v)),
                 smallest_eigenvalue=float(eig[0]),largest_eigenvalue=float(eig[-1]),
                 condition_number=None if erank<rank else float(eig[-1]/eig[0])))
            matrices[f'{eps}:{rank}:{name}']=I.tolist()
with (OUT/'geometry_information.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
metadata=dict(scope='conditional local expected information; not observed sensor error or a finite-sample fitted-decoder bound',
     assumptions=['known shared uniform subdensity rho=.6','flat field at public center','same unit radius in every group',
       'independent events','inactive clipping','selected nodal QR subspace','N2048actual integer view fractions1023/1025'],
     matrices=matrices,designs={'P0':H0.tolist(),'P1':H1.tolist(),'fine':HF.tolist()})
(OUT/'geometry_information.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
for eps in [.5,1.,2.,4.]:
    for rank in [1,2,4,7]:
        selected={r['method']:r for r in rows if r['eps']==eps and r['nodal_rank']==rank}
        ours=selected['complement_D10'];fine=selected['direct_D16']
        print(eps,rank,'CR-root ratio comp/fine',round(ours['root_bound']/fine['root_bound'],4),
              'comp condition',round(ours['condition_number'],2))
