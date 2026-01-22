# Layer1_Preprocessing/data_loader.py

import yfinance as yf
import pandas as pd
from utils.logger import log
from utils.config import START_DATE, END_DATE

def download_prices(tickers):
    data_map = {}
    for t in tickers:
        log(f"Downloading {t}...")
        df = yf.download(t, start=START_DATE, end=END_DATE, auto_adjust=False)
        if df is None or df.empty:
            log(f"{t}: no data.")
            continue
        data_map[t] = df
    return data_map

def build_closing_df(price_dict):
    closing = {}
    for t, df in price_dict.items():
        if "Adj Close" in df.columns:
            closing[t] = df["Adj Close"]
    closing_df = pd.concat(closing, axis=1).sort_index()
    closing_df.columns = closing_df.columns.droplevel(0) if isinstance(closing_df.columns, pd.MultiIndex) else closing_df.columns
    return closing_df
