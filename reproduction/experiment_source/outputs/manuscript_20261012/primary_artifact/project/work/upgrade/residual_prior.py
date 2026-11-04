from common import *
import data_and_prior as original
from torch import nn

class ResidualTimePrior(original.TimePrior):
 def __init__(self,C):
  super().__init__(C)
  # A public-field innovation head: retain the current level by construction.
  # No private current measurement enters this network's training.
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,fields,cal,dt):
  return fields+super().forward(fields,cal,dt)

def select_prior(scene,mode):
 original.TimePrior=ResidualTimePrior if mode=='residual' else BaseTimePrior

BaseTimePrior=original.TimePrior

def install_for_scene(scene):
 import json
 cfg=json.loads((B/'results'/'prior_public_selection'/'chosen.json').read_text())
 select_prior(scene,cfg[scene])

def fresh_v4(d):
 # New disjoint episodes. Only timestamps and fold positions are examined.
 n=len(d['y']);ve=d['ve'];old=np.unique(np.linspace(ve+10,n-9,3,dtype=int));v3=np.array([ve+int(f*(n-ve)) for f in [.2,.4,.8]])
 excluded=np.r_[old,v3];valid=[];median=max(1.,float(np.median(np.diff(d['ts']))))
 for fraction in [.1,.3,.65]:
  target=int(ve+fraction*(n-ve));candidates=sorted(range(ve+24,n-16),key=lambda s:abs(s-target))
  s=next(s for s in candidates if all(abs(s-e)>=24 for e in excluded) and all(abs(s-v)>=24 for v in valid) and np.max(np.diff(d['ts'][s-8:s+8]))<=4*median)
  valid.append(s)
 return valid
