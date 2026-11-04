from common import *
from mechanism import *
from experiment_io import save_json

torch.manual_seed(29);rng=np.random.default_rng(29);rows=[]
for i in range(12):
 coeff=torch.tensor(rng.normal(0,.4,(1,1,7)),requires_grad=True,dtype=torch.float64)
 mu=torch.tensor(rng.normal(0,.2,(1,1,8)),dtype=torch.float64);center=(mu@torch.tensor(IP.T))[:,:,None,:].expand(1,1,4,len(QU))
 rad=torch.ones(1,1,4,dtype=torch.float64)*.3;wt=torch.ones(1,1,4,4,dtype=torch.float64)*.15
 def obj(c):
  field=mu@torch.tensor(IP.T)+torch.einsum('ctk,qk->ctq',c,torch.tensor(NODAL_Q[:,:7]))
  pp=law(field,None,rad,center,wt,4.,[0,0,1,1]);return pp.square().sum(),pp
 loss,p=obj(coeff);grad=torch.autograd.grad(loss,coeff)[0].numpy();fd=[]
 for k in range(7):
  d=torch.zeros_like(coeff);d[0,0,k]=1e-5;fd.append(float((obj(coeff.detach()+d)[0]-obj(coeff.detach()-d)[0])/(2e-5)))
 rows.append(dict(gradient_error=float(np.max(abs(grad.ravel()-fd))),probability_sum_error=float(abs(p.detach().numpy().sum(-1)-1).max()),min_probability=float(p.detach().min())))
save_json(B/'results/mechanism_checks/exact_gradients.json',rows)
assert max(x['gradient_error'] for x in rows)<1e-6
assert max(x['probability_sum_error'] for x in rows)<1e-12
print('EXACT-GRAD',max(x['gradient_error'] for x in rows),flush=True)
