"""Author networks loaded from pinned, unmodified vendor source.

CPU scan is a reference implementation of the source CUDA recurrence, not GRU.
TIME-DMF uses author's MambaDmf+external physical-time gate (AAAI2026 version).
TTDI preserves both attention branches, positional embeddings and fusion.
"""
from common import *
import ast,math,copy,types
from torch import nn
import torch.nn.functional as F

def selective_scan_cpu(u,delta,A,Bt,Ct,D=None,z=None,delta_bias=None,delta_softplus=False,return_last_state=False):
 if delta_bias is not None:delta=delta+delta_bias[None,:,None]
 if delta_softplus:delta=F.softplus(delta)
 a=torch.exp(delta[:,:,None,:]*A[None,:,:,None])
 b=delta[:,:,None,:]*Bt[:,None,:,:]*u[:,:,None,:]
 # Associative scan (a2,b2) o (a1,b1)=(a2*a1,b2+a2*b1).
 step=1
 while step<u.shape[-1]:
  olda,oldb=a,b
  a=torch.cat([olda[...,:step],olda[...,step:]*olda[...,:-step]],dim=-1)
  b=torch.cat([oldb[...,:step],oldb[...,step:]+olda[...,step:]*oldb[...,:-step]],dim=-1)
  step*=2
 y=(b*Ct[:,None,:,:]).sum(dim=2)
 if D is not None:y=y+D[None,:,None]*u
 if z is not None:y=y*F.silu(z)
 return (y,b[...,-1]) if return_last_state else y

def load_mamba():
 path=B/'vendor/Time-DMF/model_package/Mamba.py'
 code=path.read_text(encoding='utf-8').replace('selective_scan_fn, mamba_inner_fn = None, None, None','selective_scan_fn, mamba_inner_fn = None, None').replace('causal_conv1d_fn, causal_conv1d_update = None','causal_conv1d_fn, causal_conv1d_update = None, None')
 code=code.replace('delta_t = delta_t.unsqueeze(-1).unsqueeze(0)','delta_t = delta_t.unsqueeze(-1).unsqueeze(0).expand(batch, -1, -1) if delta_t.ndim == 1 else delta_t.unsqueeze(-1)')
 mod=types.ModuleType('author_time_mamba');mod.__file__=str(path)
 exec(compile(code,str(path),'exec'),mod.__dict__)
 mod.selective_scan_fn=selective_scan_cpu
 return mod

MAMBA=load_mamba()
def timedmf(n_sites,n_times,z_size=5,hidden=128):
 path=B/'vendor/Time-DMF/model_package/mamba_dmf_module.py'
 tree=ast.parse(path.read_text(encoding='utf-8'));defs=[n for n in tree.body if isinstance(n,ast.ClassDef)]
 namespace={'torch':torch,'nn':nn,'Mamba':MAMBA}
 exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),namespace)
 parser=types.SimpleNamespace(z_size=z_size,num_slices=n_times,dmf_hidden_size=hidden,num_locations=n_sites,d_state=16,d_conv=4,expand=5)
 return namespace['MambaDmf'](parser)

def ttdi(n_sites,n_times,heads=2,layers=1,dropout=.05):
 path=B/'vendor/TTDI/compared_experiment/alg/TTDI.py'
 tree=ast.parse(path.read_text(encoding='utf-8'));defs=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
 # CLI/environment actions are not part of the model; preserve every definition.
 ns={'torch':torch,'nn':nn,'F':F,'math':math,'copy':copy,'np':np,'device':torch.device('cpu'),
     'parameters':types.SimpleNamespace(d_model_coe=1.0)}
 # Single-site feedforward width would be zero in author code. Paper assumes
 # multiple tasks; explicit minimum-width port only for the single-task datasets.
 code=ast.unparse(ast.Module(body=defs,type_ignores=[])).replace('r_T = int(0.5 * input_dim_T)','r_T = max(1, int(0.5 * input_dim_T))')
 exec(compile(code,str(path),'exec'),ns)
 net=ns['TransformerCompletionModel'](n_sites,n_times,heads,layers,dropout)
 dt=ns['get_next_divisible'](n_sites,heads);ds=ns['get_next_divisible'](n_times,heads)
 pt=ns['PositionalEncoding'](dt,0.,n_times+2)(torch.zeros(n_times,dt))
 ps=ns['PositionalEncoding'](ds,0.,n_sites+2)(torch.zeros(n_sites,ds))
 return net,pt,ps

def scan_check():
 torch.manual_seed(31);dt=torch.randn(2,3,11,dtype=torch.float64,requires_grad=True)
 u=torch.randn(2,3,11,dtype=torch.float64,requires_grad=True)
 aa=-torch.rand(3,4,dtype=torch.float64);bb=torch.randn(2,4,11,dtype=torch.float64);cc=torch.randn(2,4,11,dtype=torch.float64)
 out=selective_scan_cpu(u,dt,aa,bb,cc,delta_softplus=True)
 delta=F.softplus(dt);state=torch.zeros(2,3,4,dtype=torch.float64);ys=[]
 for k in range(11):
  state=state*torch.exp(delta[:,:,k,None]*aa[None,:,:])+delta[:,:,k,None]*bb[:,None,:,k]*u[:,:,k,None]
  ys.append((state*cc[:,None,:,k]).sum(dim=-1))
 ref=torch.stack(ys,dim=-1)
 g1=torch.autograd.grad(out.square().sum(),(u,dt),retain_graph=True)
 g2=torch.autograd.grad(ref.square().sum(),(u,dt))
 return {'forward_error':float((out-ref).abs().max()),'gradient_error':max(float((a-b).abs().max()) for a,b in zip(g1,g2))}

if __name__=='__main__':
 import json,time
 print(json.dumps(scan_check()))
 n=timedmf(4,32);st=time.time();out=n(torch.cat([torch.zeros(1),torch.ones(31)]))
 print('TIME-DMF',out[0].shape,time.time()-st)
 n,pt,ps=ttdi(4,32);out=n(torch.randn(32,4),pt,ps,1.)
 print('TTDI',out.shape)
