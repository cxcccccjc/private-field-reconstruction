from common import *
from mechanism import *
import fine_channel
from experiment_io import *
from client_codec import *
import time

def main():
 cfg=dict(scope='Controlled measurement-design test; same field decoder, four-bit packets, same epsilon; not main paper baselines',N=[2048,8192,32768],epsilon=[1.,4.],seeds=list(range(10)),families=['constant innovation','seven-atom alias pair'])
 out,hashes=begin_run('measurement_design_probe',cfg);start=time.time();rows=[];proof=[]
 C=T=1;mu=np.zeros((1,1,8));ng10=lambda N:np.array([int(.3*N),int(.2*N),int(.3*N),N-int(.3*N)*2-int(.2*N)])
 for eps in [1.,4.]:
  def fisher(cuts,D):
   q=1/(np.exp(eps)+D-1);lam=1-D*q;m=.6*np.diff(cuts)
   return float(np.sum(lam*lam*m*m/(2*q+lam*m)))
  i10=.5*(fisher(CUTS[0],10)+fisher(CUTS[1],10));i16=fisher(ATOMS,16)
  proof.append(dict(epsilon=eps,coarse_information=i10,fine_information=i16,ratio=i10/i16,
   qualifier='Constant innovation at zero, uniform sampling rho0.6, identical radius and innovation allocation; field/clock Fisher cross-block is zero.'))
 for family in cfg['families']:
  fields=[np.full(7,.2)] if family.startswith('constant') else [np.array([.5,-.5,.5,-.5,.5,-.5,0]),-np.array([.5,-.5,.5,-.5,.5,-.5,0])]
  for eps in cfg['epsilon']:
   for N in cfg['N']:
    for seed in cfg['seeds']:
     for sign,field in enumerate(fields):
      fq=field[AI][None,None];truth=field[GI][None,None];radius10=np.array([[[.9,1.,.9,1.]]]);center10=np.zeros((1,1,4,len(QU)));w10=np.ones((1,1,4,4))*.15
      radius16=np.array([[[.9,1.]]]);center16=np.zeros((1,1,2,len(QU)));w16=np.ones((1,1,2,4))*.15
      p10=law(torch.tensor(fq),None,torch.tensor(radius10),torch.tensor(center10),torch.tensor(w10),eps,[0,0,1,1]).numpy()
      p16=fine_channel.law(torch.tensor(fq),None,torch.tensor(radius16),torch.tensor(center16),torch.tensor(w16),eps,[0,0]).numpy()
      rng=np.random.default_rng(seed+5201);n10=ng10(N);n16=np.array([int(.6*N),N-int(.6*N)])
      c10=np.array([rng.multinomial(int(n10[g]),p10[0,0,g]) for g in range(4)])[None,None]
      c16=np.array([rng.multinomial(int(n16[g]),p16[0,0,g]) for g in range(2)])[None,None]
      rank=1 if family.startswith('constant') else 7
      for method in ['our (10 symbols)','our (16 symbols)','our (one partition)']:
       if method=='our (16 symbols)':pred,_=fine_channel.fit(c16,mu,radius16,center16,n16,np.ones(1),eps,[0,0],rank,steps=250,basis='atomic',clock_cut=True)
       else:
        if method=='our (one partition)':
         pu=law(torch.tensor(fq),None,torch.tensor(radius16),torch.tensor(center16),torch.tensor(w16),eps,[0,0]).numpy()
         cu=np.array([rng.multinomial(int(n16[g]),pu[0,0,g]) for g in range(2)])[None,None]
         pred,_=fit(cu,mu,radius16,center16,n16,np.ones(1),eps,[0,0],rank,steps=250,basis='atomic',clock_cut=True)
        else:pred,_=fit(c10,mu,radius10,center10,n10,np.ones(1),eps,[0,0,1,1],rank,steps=250,basis='atomic',clock_cut=True)
       rows.append(dict(family=family,epsilon=eps,N=N,seed=seed,sign=sign,method=method,rmse=float(np.sqrt(np.mean((pred-truth)**2)))))
    write_rows(out/'metrics.csv',rows);print('DESIGN',family,eps,N,flush=True)
 save_json(out/'fisher.json',proof)
 ratios=[]
 for D in [10,16]:
  for eps in [0,.5,1.,2.,4.,8.,20.]:
   actual,bound=exact_ratio(eps,D);assert actual<=bound;ratios.append(dict(D=D,epsilon=eps,maximum_ratio=str(actual),bound=str(bound)))
 ledger=ReleaseLedger(2);ctx=PublicContext(1.,tuple(CUTS[0]),.5,-1,1,tuple(np.zeros(8)))
 a=ledger.release('trusted-slot1',ctx,(True,.7,.3));b=ledger.release('trusted-slot1',ctx,(False,None,None));assert a==b and ledger.spent==1 and len(a)==1
 save_json(out/'client_checks.json',dict(ratios=ratios,retransmission_cached=True,ledger_epsilon_spent=ledger.spent,payload_bytes=1,coins='secrets, independent of public schedule/group assignment'))
 end_run(out,hashes,rows,start)

if __name__=='__main__':main()
