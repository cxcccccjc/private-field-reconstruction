from pathlib import Path
import sys
B=Path(__file__).resolve().parent
P=B.parent/'proposal'
sys.path.insert(0,str(P/'runtime'))
sys.path.insert(0,str(P/'lp_runtime_v117'))
sys.path.insert(0,str(B/'runtime_portable'))
import numpy as np,torch
torch.set_num_threads(2)
def sha(path):
 import hashlib
 return hashlib.sha256(Path(path).read_bytes()).hexdigest()
