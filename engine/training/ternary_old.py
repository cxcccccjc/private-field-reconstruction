"""Original PCKV-UE single-event route plus independently public-selected context.

The eight-coordinate ternary output is not OUE. Registered N is explicit;
signed counts do not sum to N. Raw and adapted runs are exclusive simulated
protocols; no pair of reports is released by a real participant in this study.
"""
from pathlib import Path
import sys,json,csv,time,shutil,argparse,itertools
SCRIPT=Path(__file__).resolve();ROUND=SCRIPT.parents[1];REPO=ROUND.parent.parent
sys.path.insert(0,str(ROUND))
from round_common import np,digest,save_json,write_rows,serial
from data_and_prior import scene_data
from protocol import draw_records,encode
from mechanism import GRID,ATOMS
from validate_models import WORLDS
from baseline_validation import calibration_context

def params(eps):
    ee=np.exp(float(eps));return .5,2/(ee+3),ee/(ee+1)


def decoded(counts,N,eps):
    """Original Eq13/14, Algorithm4 correction with ell=1."""
    a,b,p=params(eps);pair=np.asarray(counts,dtype=float)
    frequency=np.clip((pair.sum(-1)/N-b)/(a-b),1/N,1.)
    matrix=np.array([[a*p-b/2,a*(1-p)-b/2],[a*(1-p)-b/2,a*p-b/2]])
    latent=(pair-N*b/2)@np.linalg.inv(matrix).T
    latent=np.clip(latent,0,N*frequency[...,None])
    mean=(latent[...,0]-latent[...,1])/(N*frequency)
    return frequency,mean


def encode_ue(records,center,radius,eps,seed):
    C,T,N=records['A'].shape;a,b,p=params(eps);rng=np.random.default_rng(seed+21019)
    counts=np.zeros((C,T,8,2),dtype=np.int64)
    for c in range(C):
        for t in range(T):
            u=records['u'][c,t];active=records['A'][c,t]
            key=np.where(active,np.minimum(6,np.searchsorted(ATOMS,u,side='right')-1),7)
            r=np.clip((records['y'][c,t]-np.interp(u,GRID,center[c,t]))/radius[c,t],-1,1)
            r=np.where(active,r,0.);v=np.where(rng.random(N)<(1+r)/2,1,-1)
            coins=rng.random((N,8));report=np.where(coins<b/2,-1,np.where(coins<b,1,0)).astype(np.int8)
            own=coins[np.arange(N),key]
            report[np.arange(N),key]=np.where(own<a*p,v,np.where(own<a,-v,0))
            # Registered bad IDs each send one legal one-hot ternary vector.
            bad=records['bad'][c];report[bad]=0;report[bad,6]=1
            counts[c,t,:,0]=(report==1).sum(0);counts[c,t,:,1]=(report==-1).sum(0)
            if np.any(counts[c,t].sum(-1)>N):raise RuntimeError('Per-key UE count budget exceeded N.')
    return counts


def contexts(mu,R,errors,d):
    C,T,Q=mu.shape;cal=calibration_context(mu,R,errors)
    midpoint=(d['lo']+d['hi'])/2;bound=(d['hi']-d['lo'])/2
    rawcenter=np.broadcast_to(midpoint[:,None,None],(C,T,Q)).copy()
    rawradius=np.broadcast_to(bound[:,None],(C,T)).copy()
    return {'raw':(rawcenter,rawradius),'old':(mu.copy(),cal['old_radius']),
            'cal':(cal['prior'].copy(),cal['radius'])},cal['prior']


def field(counts,N,eps,center,radius,d):
    _,means=decoded(counts,N,eps)
    nodes=np.minimum(6,np.searchsorted(ATOMS,GRID,side='right')-1)
    result=center+radius[:,:,None]*means[...,:7][:,:,nodes]
    return np.clip(result,d['lo'][:,None,None],d['hi'][:,None,None])


def fused(author,prior,gamma,d):
    return np.clip(gamma*author+(1-gamma)*prior,d['lo'][:,None,None],d['hi'][:,None,None])
