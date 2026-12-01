"""Center a contextual order prediction on the base rate of the versions that can be compared."""
import numpy as np


def correct_odds(base, predicted, reference, strength=1.):
    """Transfer a relative log-odds change from a survival model to a matched outcome population."""
    base,predicted,reference=np.broadcast_arrays(base,predicted,reference)
    if any(not np.isfinite(p).all() or np.any((p<0)|(p>1)) for p in (base,predicted,reference)):
        raise ValueError("Every order probability must be finite and between zero and one")
    eps=1e-7
    p=np.clip(predicted,eps,1-eps);r=np.clip(reference,eps,1-eps)
    offset=strength*(np.log(p)-np.log1p(-p)-np.log(r)+np.log1p(-r))
    tilted=base*np.exp(np.clip(offset,-50,50))
    return tilted/(tilted+(1-base))
