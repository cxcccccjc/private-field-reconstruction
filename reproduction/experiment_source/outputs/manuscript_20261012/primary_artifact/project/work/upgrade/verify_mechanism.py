from common import *
from mechanism import *
from author_models import scan_check
from experiment_io import save_json
from scipy.optimize import minimize
from scipy.integrate import quad
import time

def main():
 rng=np.random.default_rng(20261007);out=B/'results'/'mechanism_checks';out.mkdir(parents=True,exist_ok=True)
 # Identifiability within seven atom-wise constants, known positive densities.
 ranks=[]
 for repeat in range(30):
  rows=[]
  for view in [0,1]:
   w=.6*rng.dirichlet(np.ones(4));den=PBI@w
   for j in range(4):
    ix=(np.minimum(3,np.searchsorted(CUTS[view],QU,side='right')-1)==j)
    rows.append(np.array([(QW*den*ix*(AI==k)).sum() for k in range(7)]))
  a=np.array(rows);sv=np.linalg.svd(a,compute_uv=False)
  ranks.append({'rank':int(np.linalg.matrix_rank(a)),'smallest_singular':float(sv[-1]),'condition':float(sv[0]/sv[-1])})
 uniform=np.array([[np.sum(QW*(np.minimum(3,np.searchsorted(CUTS[0],QU,side='right')-1)==j)*(AI==k)) for k in range(7)] for j in range(4)])
 hidden=np.array([.2,-.2,.2,-.2,.2,-.2,0.])
 ident={'complementary_trials':ranks,'single_partition_rank':int(np.linalg.matrix_rank(uniform)),
  'single_partition_null_error':float(np.max(np.abs(uniform@hidden))),
  'family':'seven constant atoms only; not arbitrary continuous curves or unrestricted eight-node decoders'}
 # Compare profile water filling with a generic convex program, and gradients.
 prof=[];ng=np.array([614,410,614,410]);frac=ng/ng.sum()
 for trial in range(12):
  p=rng.dirichlet(np.ones(10)*5,size=4);h=rng.dirichlet(np.ones(10),size=4);alpha=.01+.015*(trial%4)
  f=.93*p+.07*h
  vv,gg,aa=global_profile(p[None,None],f[None,None],ng,alpha);a=aa[0,0]
  q=np.maximum((1-a[:,None])*p,1e-12)
  # Obtain exact q at returned a, retaining its normalization.
  for g in range(4):
   lo,hi=0.,1.
   for _ in range(50):
    m=(lo+hi)/2
    if np.maximum((1-a[g])*p[g],m*f[g]).sum()>1:hi=m
    else:lo=m
   q[g]=np.maximum((1-a[g])*p[g],(lo+hi)/2*f[g])
  def obj(x):return float((frac[:,None]*f*(np.log(f)-np.log(x[:40].reshape(4,10)))).sum())
  def jac(x):return np.r_[(-frac[:,None]*f/x[:40].reshape(4,10)).ravel(),np.zeros(4)]
  def constraint(x):return x[:40].reshape(4,10)-(1-x[40:,None])*p
  cons=[{'type':'eq','fun':lambda x:x[:40].reshape(4,10).sum(axis=1)-1},
   {'type':'ineq','fun':lambda x:constraint(x).ravel()},
   {'type':'ineq','fun':lambda x:alpha-frac@x[40:]}]
  ref=minimize(obj,np.r_[q.ravel(),a],jac=jac,bounds=[(1e-9,1)]*40+[(0,.99)]*4,
    constraints=cons,method='SLSQP',options={'ftol':1e-11,'maxiter':500})
  direction=np.zeros_like(p);direction[0,0]=1;direction[0,1]=-1;hstep=1e-5
  vp=global_profile((p+hstep*direction)[None,None],f[None,None],ng,alpha)[0].item()
  vm=global_profile((p-hstep*direction)[None,None],f[None,None],ng,alpha)[0].item()
  grad=float((gg[0,0]*direction).sum());fd=(vp-vm)/(2*hstep)
  prof.append(dict(trial=trial,reference_success=bool(ref.success),loss=float(vv.item()),reference_loss=float(ref.fun),
   objective_error=abs(float(vv.item())-ref.fun),budget=float(frac@a),cap=alpha,
   reference_violation=float(max(0,-constraint(ref.x).min(),frac@ref.x[40:]-alpha)),gradient_error=abs(fd-grad)))
 # Client privacy is exact; decoder numerical quadrature is a separate issue.
 priv=[]
 for eps in [.5,1.,2.,4.,8.]:
  q=1/(np.exp(eps)+9);lam=1-10*q;rr=np.full((10,10),q)+lam*np.eye(10)
  priv.append(dict(epsilon=eps,maximum_ratio=float((rr[:,None,:]/rr[None,:,:]).max()),bound=float(np.exp(eps)),row_sum_error=float(abs(rr.sum(axis=1)-1).max())))
 # Measure quadrature error against high-accuracy continuous integration.
 quadrature=[]
 for trial in range(20):
  fg=rng.normal(0,.4,8);mu=rng.normal(0,.25,8);R=.25;w=.6*rng.dirichlet(np.ones(4))
  fq=fg@IP.T;mq=mu@IP.T;cent=mq[None,None,None,:];rad=np.array([[[R]]]);weights=w[None,None,None,:]
  pp=law(torch.tensor(fq[None,None]),None,torch.tensor(rad),torch.tensor(cent),torch.tensor(weights),4.,[trial%2]).numpy().ravel()
  exact=[];q=1/(np.exp(4)+9);lam=1-10*q;cuts=CUTS[trial%2]
  def density(u):return float(w@np.array([4*(1-u)**3,12*u*(1-u)**2,12*u*u*(1-u),4*u**3]))
  for j in range(4):
   mass=quad(density,cuts[j],cuts[j+1],epsabs=1e-11)[0]
   value=quad(lambda u:density(u)*np.clip((np.interp(u,GRID,fg)-np.interp(u,GRID,mu))/R,-1,1),cuts[j],cuts[j+1],epsabs=1e-9,points=GRID[(GRID>cuts[j])&(GRID<cuts[j+1])],limit=100)[0]
   exact.extend([q+lam*(mass+value)/2,q+lam*(mass-value)/2])
  exact.extend([q+lam*.4/2]*2)
  quadrature.append(float(np.max(abs(pp-np.array(exact)))))
 checks={'identifiability':ident,'profile':prof,'privacy':priv,'scan':scan_check(),
  'quadrature_max_probability_error':max(quadrature),'quadrature_mean_probability_error':float(np.mean(quadrature))}
 save_json(out/'checks.json',checks)
 print('CHECKS',dict(rank_min=min(r['rank'] for r in ranks),profile_error=max(r['objective_error'] for r in prof),
  gradient_error=max(r['gradient_error'] for r in prof),budget_violation=max(r['budget']-r['cap'] for r in prof),quadrature_error=max(quadrature)),flush=True)
 assert all(r['rank']==7 for r in ranks)
 assert all(r['reference_success'] for r in prof)
 assert max(r['objective_error'] for r in prof)<2e-5
 assert max(r['budget']-r['cap'] for r in prof)<1e-12
 assert max(r['gradient_error'] for r in prof)<.005

if __name__=='__main__':main()
