"""Learn linear survival utilities from lifetimes or known within-region winners."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit

from stylebench.analysis.hazard import Hazard


class BradleyTerry:
    def __init__(self, penalty):
        self.penalty = penalty

    def fit(self, differences):
        """Each row contains winner features minus loser features."""
        if len(differences) == 0:
            raise ValueError("BT needs a strict training pair")

        def objective(weights):
            margin = differences @ weights
            loss = np.logaddexp(0., -margin).sum() + .5 * self.penalty * (weights @ weights)
            grad = self.penalty * weights - differences.T @ expit(-margin)
            return loss, grad

        opt = minimize(objective, np.zeros(differences.shape[1]), jac=True, method="L-BFGS-B",
                       options={"ftol": 1e-12, "maxiter": 2000})
        if not opt.success or not np.isfinite(opt.fun):
            raise RuntimeError(f"BT fit failed: {opt.message}")
        self.weights = opt.x
        return self


def fit_utilities(X, pairs, ticks, config):
    """Return three coefficient sets on the same higher-means-longer utility scale."""
    ridge = config["slope_penalty"]
    region_ids = {}
    columns = [region_ids.setdefault(region, len(region_ids)) for region in pairs.regions]
    shifts = csr_matrix((np.ones(len(ticks)), (np.arange(len(ticks)), columns)), shape=(len(ticks), len(region_ids)))
    beta_penalties = np.full(X.shape[1], ridge)
    region_penalties = np.full(len(region_ids), config["region_penalty"])
    fits = {}
    for arm, design, penalty in (("pooled_raw", X, ridge),
                                 ("region_raw", hstack([X, shifts], format="csr"),
                                  np.r_[beta_penalties, region_penalties])):
        model = Hazard(config["bands"], penalty).fit(design, ticks, np.ones(len(ticks), dtype=bool))
        fits[arm] = dict(utility_weights=(-model.weights[:X.shape[1]]).tolist(),
                         kill_intercepts=model.intercepts.tolist())
        if arm == "region_raw":
            fits[arm]["kill_shifts"] = [dict(path=path, name=name, shift=float(model.weights[X.shape[1] + j]))
                                       for (path, name), j in region_ids.items()]
    bt = BradleyTerry(ridge).fit(X[pairs.winner] - X[pairs.loser])
    fits["bt"] = dict(utility_weights=bt.weights.tolist())
    return fits
