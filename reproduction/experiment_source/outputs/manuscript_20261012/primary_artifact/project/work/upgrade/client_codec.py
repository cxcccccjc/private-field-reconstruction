"""Reference local encoder with secret randomness, fixed-length payloads and
an explicit release ledger. Public experiment seeds are not deployment coins.
"""
import math,secrets,bisect
from decimal import Decimal,localcontext,ROUND_FLOOR
from functools import lru_cache
from dataclasses import dataclass

@lru_cache(None)
def retention_threshold(epsilon,D):
 if not 0<=epsilon<=20:raise ValueError('Supported public epsilon range: [0,20]')
 with localcontext() as ctx:
  ctx.prec=80;e=Decimal(str(epsilon)).exp();x=(e-1)/(e+D-1)*(1<<64)
  # One integer unit outward guard gives retention no larger than the ideal
  # lambda. The finite-bit mechanism is therefore at least as private.
  return max(0,int(x.to_integral_value(rounding=ROUND_FLOOR))-1)

@dataclass(frozen=True)
class PublicContext:
 epsilon:float
 cuts:tuple
 radius:float
 lower:float
 upper:float
 mu:tuple
 innovation:bool=True

def encode_event(active,u,value,context):
 K=len(context.cuts)-1;D=2*(K+1)
 if not 1<=D<=256 or context.radius<=0:raise ValueError('Invalid public context')
 if active:
  u=min(1.,max(0.,float(u)));key=min(K-1,max(0,bisect.bisect_right(context.cuts,u)-1))
  if context.innovation:
   pos=u*(len(context.mu)-1);j=min(len(context.mu)-2,int(pos));a=pos-j;center=context.mu[j]*(1-a)+context.mu[j+1]*a
  else:center=(context.lower+context.upper)/2
  y=min(context.upper,max(context.lower,float(value)));r=max(-1.,min(1.,(y-center)/context.radius))
 else:key=K;r=0.
 sign=0 if secrets.randbits(64)<int((1+r)/2*(1<<64)) else 1
 latent=2*key+sign;threshold=retention_threshold(context.epsilon,D)
 z=latent if secrets.randbits(64)<threshold else secrets.randbelow(D)
 return bytes([z])

class ReleaseLedger:
 def __init__(self,total_epsilon):self.limit=float(total_epsilon);self.spent=0.;self.cache={}
 def release(self,public_slot,context,event):
  # public_slot must come from the client's trusted schedule and assignment.
  if public_slot in self.cache:
   saved_ctx,payload=self.cache[public_slot]
   if saved_ctx!=context:raise ValueError('A public context cannot change after release')
   return payload
  if self.spent+context.epsilon>self.limit+1e-12:raise ValueError('Privacy budget exhausted')
  payload=encode_event(*event,context);self.cache[public_slot]=(context,payload);self.spent+=context.epsilon
  return payload

def exact_ratio(epsilon,D):
 with localcontext() as ctx:
  ctx.prec=80;l=Decimal(retention_threshold(epsilon,D));m=Decimal(1<<64)
  return (m+(D-1)*l)/(m-l),Decimal(str(epsilon)).exp()
