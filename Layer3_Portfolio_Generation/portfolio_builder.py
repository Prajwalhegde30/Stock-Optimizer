# Layer3_Portfolio_Generation/portfolio_builder.py

import numpy as np
import pandas as pd

def build_portfolio_returns(returns_df: pd.DataFrame, weights_df: pd.DataFrame):
    portfolio_returns = {}
    for col in weights_df.columns:
        w = weights_df[col].values
        rets = returns_df[weights_df.index]
        series = pd.Series(np.nansum(rets.values * w, axis=1), index=rets.index)
        portfolio_returns[col] = series
    return pd.DataFrame(portfolio_returns)
