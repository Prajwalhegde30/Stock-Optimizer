# Layer2_Optimization/risk_parity.py

import numpy as np
from .mean_variance import weight_bounds, constraint_sum_to_one
from scipy.optimize import minimize

def risk_parity_weights(cov_matrix):
    n = cov_matrix.shape[0]
    bounds = weight_bounds(n, 0.0, 1.0)
    start = np.repeat(1.0 / n, n)

    def objective(w):
        port_var = w.T @ cov_matrix @ w
        mc = cov_matrix @ w
        rc = w * mc
        target = port_var / len(w)
        return np.sum((rc - target) ** 2)

    cons = (constraint_sum_to_one(),)
    res = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=cons)
    w = res.x
    w[w < 1e-8] = 0.0
    if w.sum() == 0:
        return np.repeat(1.0 / n, n)
    return w / w.sum()
