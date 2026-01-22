# Layer3_Portfolio_Generation/portfolio_compare.py

import numpy as np
import pandas as pd

def max_drawdown(returns):
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return dd.min()

def compute_performance(returns_df: pd.DataFrame, rf=0.0):
    rows = {}
    for col in returns_df.columns:
        r = returns_df[col].dropna()
        ann_ret = r.mean() * 252
        ann_vol = r.std() * (252 ** 0.5)
        sharpe = (ann_ret - rf) / ann_vol if ann_vol != 0 else 0
        downside = r[r < 0]
        sortino = ((ann_ret - rf) / (downside.std() * (252 ** 0.5))) if downside.std() > 0 else 0
        mdd = max_drawdown(r)
        rows[col] = {
            "Annual Return": ann_ret,
            "Annual Vol": ann_vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max Drawdown": mdd
        }
    return pd.DataFrame(rows).T
