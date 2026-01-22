# Layer2_Optimization/optimizer_master.py

import pandas as pd
from .mean_variance import maximize_sharpe, min_variance
from .risk_parity import risk_parity_weights
from .gmv import gmv_weights
from .hrp import hrp_allocation
from .gerber import gerber_covariance, gerber_inverse_var_weights
from sklearn.covariance import LedoitWolf
from utils.config import RISK_FREE_RATE

def build_all_portfolios(predicted_returns_df: pd.DataFrame):
    returns = predicted_returns_df.dropna()
    mu = returns.mean()
    cov = returns.cov()

    lw = LedoitWolf().fit(returns.values)
    cov_lw = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)

    w_max_sharpe = maximize_sharpe(mu.values, cov.values, rf=RISK_FREE_RATE)
    w_min_var = min_variance(cov.values)
    w_rp = risk_parity_weights(cov.values)
    w_gmv = gmv_weights(cov.values)
    w_hrp = hrp_allocation(cov.values)

    gerber_cov = gerber_covariance(returns)
    w_gerber = gerber_inverse_var_weights(gerber_cov)

    all_weights = pd.DataFrame({
        "Markowitz_MaxSharpe": w_max_sharpe,
        "Markowitz_MinVar": w_min_var,
        "RiskParity": w_rp,
        "GMV": w_gmv,
        "HRP": w_hrp,
        "Gerber_InvVar": w_gerber.values
    }, index=returns.columns)

    return all_weights
