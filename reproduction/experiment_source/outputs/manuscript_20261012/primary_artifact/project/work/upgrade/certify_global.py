"""Global outer LP for the seven-atom, unclipped escape-channel family.
Not a coverage claim for an arbitrary neural decoder or misspecified real field.
The malicious budget is shared by the public cohorts, including discarded ones.
"""
from common import *
from mechanism import CUTS,ATOMS,QU,QW,PBI,AI
from scipy.optimize import linprog
from experiment_io import *
import math,time

def matrices(view,eps):
 q=1/(np.exp(eps)+9);lam=1-10*q
 bn=np.minimum(3,np.searchsorted(CUTS[view],QU,side='right')-1)
 mb=np.array([(QW[:,None]*PBI*(bn==j)[:,None]).sum(0) for j in range(4)])
 gb=np.array([[(QW[:,None]*PBI*(bn==j)[:,None]*(AI==k)[:,None]).sum(0) for k in range(7)] for j in range(4)]).transpose(0,2,1)
 p0=np.full(10,q);p0[8:]+=lam/2;pw=np.zeros((10,4));pv=np.zeros((10,28))
 for j in range(4):
  for i,sign in enumerate([1,-1]):pw[2*j+i]=lam/2*mb[j];pv[2*j+i]=sign*lam/2*gb[j].ravel()
 pw[8:]=-lam/2
 return p0,pw,pv

def solve(obj,A,b,E,e,bounds):
 r=linprog(obj,A_ub=np.array(A),b_ub=np.array(b),A_eq=np.array(E),b_eq=np.array(e),bounds=bounds,method='highs')
 if not r.success:return None,{'status':int(r.status)}
 A=np.array(A);b=np.array(b);E=np.array(E);e=np.array(e)
 y=np.minimum(r.ineqlin.marginals,0);v=r.eqlin.marginals;res=obj-A.T@y-E.T@v
 lo=np.array([x[0] for x in bounds]);hi=np.array([x[1] for x in bounds]);term=np.where(res>=0,res*lo,res*hi)
 mag=1+abs(y*b).sum()+abs(v*e).sum()+abs(term).sum()+np.maximum(abs(lo),abs(hi))@(abs(obj)+abs(A).T@abs(y)+abs(E).T@abs(v))
 guard=1024*np.finfo(float).eps*mag+1e-9;bound=float(y@b+v@e+term.sum()-guard)
 return bound,{'status':0,'dual_gap':float(obj@r.x-bound),'violation':float(max(0,(A@r.x-b).max(),abs(E@r.x-e).max()))}

def clock_box(freq,eps,ng,N,alpha,radii,independent=False):
 # x = s[2], u[8], qkey[10]; u=s*w, sum(w)<=1.
 G=2;nv=20;A=[];b=[];E=[];e=[]
 def add(row,rhs):A.append(row);b.append(rhs)
 row=np.zeros(nv);row[:2]=-np.array(ng);add(row,alpha*N-sum(ng))
 for g,view in enumerate([0,1]):
  p0,pw,_=matrices(view,eps);p0=p0.reshape(5,2).sum(1);pw=pw.reshape(5,2,4).sum(1)
  row=np.zeros(nv);row[g]=-1;row[2+4*g:2+4*g+4]=1;add(row,0)
  if independent:
   row=np.zeros(nv);row[g]=-ng[g];add(row,alpha*N-ng[g])
  for j in range(5):
   row=np.zeros(nv);row[g]=p0[j];row[2+4*g:2+4*g+4]=pw[j];row[10+5*g+j]=-1;add(row,0)
  row=np.zeros(nv);row[10+5*g:10+5*g+5]=1;E.append(row);e.append(1)
 low=np.maximum(0,freq-radii[:,None]).reshape(2,5,2).sum(2);high=np.minimum(1,freq+radii[:,None]).reshape(2,5,2).sum(2)
 bounds=[(max(0,1-alpha*N/ng[g]),1) for g in range(2)]+[(0,1)]*8+list(zip(low.ravel(),high.ravel()))
 boxes=[]
 for i in range(8):
  obj=np.zeros(nv);obj[2+i]=1;l,_=solve(obj,A,b,E,e,bounds);h,_=solve(-obj,A,b,E,e,bounds)
  if l is None or h is None:return None
  boxes.append((max(0,l),min(1,-h)))
 return np.array(boxes).reshape(2,4,2)

def intervals(freq,eps,ng,N,alpha,beta=.05,independent=False,radius_override=None):
 G=2;D=7;nv=2+8+7+56+20;ci=10;vi=17;qi=73
 radii=np.sqrt(np.log(2*G*10/beta)/(2*np.array(ng))) if radius_override is None else np.full(2,radius_override)
 boxes=clock_box(freq,eps,ng,N,alpha,radii,independent)
 if boxes is None:return None,{'failure':'clock'}
 A=[];b=[];E=[];e=[]
 def add(row,rhs):A.append(row);b.append(rhs)
 if not independent:
  row=np.zeros(nv);row[:2]=-np.array(ng);add(row,alpha*N-sum(ng))
 for g,view in enumerate([0,1]):
  p0,pw,pv=matrices(view,eps);ui=2+4*g;vg=vi+28*g;qg=qi+10*g
  row=np.zeros(nv);row[g]=-1;row[ui:ui+4]=1;add(row,0)
  if independent:
   row=np.zeros(nv);row[g]=-ng[g];add(row,alpha*N-ng[g])
  for j in range(10):
   row=np.zeros(nv);row[g]=p0[j];row[ui:ui+4]=pw[j];row[vg:vg+28]=pv[j];row[qg+j]=-1;add(row,0)
  row=np.zeros(nv);row[qg:qg+10]=1;E.append(row);e.append(1)
  for i in range(4):
   ul,uh=boxes[g,i]
   for k in range(D):
    cl,ch=-.7,.7;v=vg+i*D+k;c=ci+k;u=ui+i
    # McCormick outer hull of v=u*c, with shared field coefficients.
    for a1,a2,rhs,sign in [(ul,cl,ul*cl,-1),(uh,ch,uh*ch,-1),(uh,cl,-uh*cl,1),(ul,ch,-ul*ch,1)]:
     row=np.zeros(nv);row[v]=sign
     if sign<0:row[c]=a1;row[u]=a2
     else:row[c]=-a1;row[u]=-a2
     add(row,rhs)
 vlo=[]
 for g in range(2):
  for i in range(4):
   ul,uh=boxes[g,i]
   vlo.extend([(min(-.7*ul,-.7*uh),max(.7*ul,.7*uh))]*D)
 bounds=[(max(0,1-alpha*N/ng[g]),1) for g in range(2)]+list(map(tuple,boxes.reshape(8,2)))+[(-.7,.7)]*D+vlo+list(zip(np.maximum(0,freq-radii[:,None]).ravel(),np.minimum(1,freq+radii[:,None]).ravel()))
 result=[];audit=[]
 for k in range(D):
  obj=np.zeros(nv);obj[ci+k]=1;l,a=solve(obj,A,b,E,e,bounds);h,aa=solve(-obj,A,b,E,e,bounds)
  if l is None or h is None:return None,{'failure':'field','detail':[a,aa]}
  result.append((max(-.7,l),min(.7,-h)));audit.extend([a,aa])
 return np.array(result),{'max_dual_gap':max(a['dual_gap'] for a in audit),'max_violation':max(a['violation'] for a in audit),'packet_band_radii':radii.tolist()}

def main():
 cfg=dict(family='seven constant atoms, Bernstein-3 time densities, bounded raw escape branch, no measurement noise',N=[4096,65536],alpha=[0.,.05],repetitions=20,
  cohorts='only the two escape cohorts (each20% of total roster), with shared malicious cap alpha*N',confidence=.95,
  claim='conditional simultaneous outer coverage under this declared family; not a real-field neural certificate')
 out,hashes=begin_run('global_outer_LP',cfg);started=time.time();rng=np.random.default_rng(91073);rows=[];stored=[]
 coef=np.array([.22,-.15,.3,-.27,.1,.42,-.12]);w=np.array([[.06,.12,.18,.24],[.12,.18,.12,.18]])
 pop=[]
 for g in range(2):
  p0,pw,pv=matrices(g,4.);pop.append(p0+pw@w[g]+pv@(w[g,:,None]*coef[None,:]).ravel())
 pop=np.array(pop);assert np.allclose(pop.sum(1),1)
 ci,diag=intervals(pop,4.,[200000000000,200000000000],10**12,0,radius_override=1e-6)
 assert ci is not None and np.all((coef>=ci[:,0]-1e-7)&(coef<=ci[:,1]+1e-7))
 save_json(out/'population.json',dict(intervals=ci,width=float(np.max(ci[:,1]-ci[:,0])),audit=diag))
 for N in cfg['N']:
  ng=[int(.2*N)]*2
  for alpha in cfg['alpha']:
   for rep in range(cfg['repetitions']):
    budget=int(alpha*N);a0=budget//2 if rep%2 else budget;a1=budget-a0;bad=np.minimum([a0,a1],ng)
    counts=[]
    for g in range(2):
     z=rng.multinomial(ng[g]-bad[g],pop[g]);z[6 if g==0 else 0]+=bad[g];counts.append(z)
    freq=np.array(counts)/np.array(ng)[:,None]
    for independent in [False,True]:
     ci,diag=intervals(freq,4.,ng,N,alpha,independent=independent)
     covered=ci is not None and bool(np.all((coef>=ci[:,0]-1e-7)&(coef<=ci[:,1]+1e-7)))
     rows.append(dict(N=N,alpha=alpha,rep=rep,cap='independent' if independent else 'global',covered=covered,solver_success=ci is not None,
      mean_width=float(np.mean(ci[:,1]-ci[:,0])) if ci is not None else 1.4,max_violation=diag.get('max_violation',-1),max_dual_gap=diag.get('max_dual_gap',-1)))
     stored.append(dict(N=N,alpha=alpha,rep=rep,independent=independent,intervals=ci,audit=diag))
   print('LP',N,alpha,flush=True);write_rows(out/'metrics.csv',rows)
 save_json(out/'intervals.json',stored);end_run(out,hashes,rows,started)

if __name__=='__main__':main()
