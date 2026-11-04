"""Selected correction: missing-direction prior, no fixed public-error box."""
import core
from core import np,u,m

def predict(packet,scene,epsilon,policy,base_prediction):
    inp={k:np.asarray(packet[k]) for k in u.ALLOWLIST}
    assert epsilon>0 and np.isfinite(epsilon)
    for key in ['counts','ng','mu','errors','rad','lo','hi','centers']:
        assert np.isfinite(inp[key]).all(), 'Nonfinite public/report input: '+key
    assert np.isfinite(inp['counts']).all() and np.all(inp['counts']>=0)
    assert np.all(inp['counts'].sum(-1)==inp['ng']) and np.all(inp['ng']>0)
    assert np.isfinite(inp['mu']).all() and np.isfinite(inp['errors']).all()
    assert np.all(inp['rad']>0) and np.all(inp['lo']<=inp['hi'])
    assert np.allclose(inp['centers'],(inp['mu']@m.IP.T)[:,:,None,:],rtol=0,atol=1e-12)
    lo=inp['lo'][:,None,None];hi=inp['hi'][:,None,None]
    center=np.clip(inp['mu']+inp['errors'].mean(0),lo,hi)
    base=np.asarray(base_prediction,dtype=float).copy();assert base.shape==center.shape
    invalid=~np.isfinite(base);base[invalid]=center[invalid];base=np.clip(base,lo,hi)
    try:
        aux,diag=core.fit(inp,scene,epsilon,policy['inherited'],strength=.25,hard=False)
        if not np.isfinite(aux).all():raise FloatingPointError('Nonfinite auxiliary')
    except (ValueError,FloatingPointError,RuntimeError,AssertionError,np.linalg.LinAlgError) as exc:
        aux=center.copy();diag=dict(fallback='public_center',error=repr(exc))
    w=policy['weight'];assert np.isfinite(w) and 0<=w<=1
    out=np.clip(base+w*(aux-base),lo,hi)
    assert np.isfinite(out).all()
    return out,dict(auxiliary=diag,base_fallback_nodes=int(invalid.sum()))
