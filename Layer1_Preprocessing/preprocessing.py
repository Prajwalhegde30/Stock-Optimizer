# Layer1_Preprocessing/preprocessing.py

import pandas as pd

def compute_returns(closing_df: pd.DataFrame) -> pd.DataFrame:
    return closing_df.pct_change().dropna()
