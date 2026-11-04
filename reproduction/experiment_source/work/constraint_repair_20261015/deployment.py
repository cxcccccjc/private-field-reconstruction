"""Deployment boundary for the repaired decoder, with explicit numerical fallback.

The scientific core is frozen. This wrapper rejects malformed public/report
inputs, and guards both inherited Base failures and auxiliary numerical failures.
It never accepts a target field as an inference argument.
"""
import core
from core import np,u,m

def predict(packet,scene,epsilon,policy,base_prediction):
    inp={k:np.asarray(packet[k]) for k in u.ALLOWLIST}
    assert epsilon>0 and np.isfinite(epsilon)
    assert np.isfinite(inp['counts']).all() and np.all(inp['counts']>=0)
    assert np.all(inp['counts'].sum(-1)==inp['ng']) and np.all(inp['ng']>0)
    assert np.all(inp['lo']<=inp['hi'])
    assert np.isfinite(inp['mu']).all() and np.isfinite(inp['errors']).all()
    assert np.isfinite(inp['rad']).all() and np.all(inp['rad']>0)
    expected=(inp['mu']@m.IP.T)[:,:,None,:]
    assert np.allclose(inp['centers'],expected,atol=1e-12,rtol=0), 'Predictor and registered encoder center disagree'
    lo,hi,center,_=core.envelope(inp)
    base=np.asarray(base_prediction,dtype=float).copy();assert base.shape==center.shape
    invalid=~np.isfinite(base);base[invalid]=center[invalid];base=np.clip(base,lo,hi)
    try:
        aux,diag=core.fit(inp,scene,epsilon,policy['inherited'])
        if not np.isfinite(aux).all():raise FloatingPointError('Nonfinite auxiliary prediction')
    except (ValueError,FloatingPointError,RuntimeError,AssertionError,np.linalg.LinAlgError) as exc:
        aux=center.copy();diag=dict(fallback='public_center',error=repr(exc))
    pred=core.mix(base,np.clip(aux,lo,hi),policy['weights']['our'],inp)
    return pred,dict(auxiliary=diag,base_fallback_nodes=int(invalid.sum()))
