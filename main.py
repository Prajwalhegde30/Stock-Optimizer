# main.py

from utils.helpers import ensure_dirs
from utils.config import TECH_LIST, LOOKBACK_WINDOW, RISK_FREE_RATE
from utils.logger import log

from Layer1_Preprocessing.data_loader import download_prices, build_closing_df
from Layer1_Preprocessing.preprocessing import compute_returns

from Layer1_LSTM.train_lstm import train_lstm_model
from Layer1_LSTM.evaluate_lstm import lstm_predict
from Layer1_LSTM.metrics import compute_basic_metrics

from Layer2_Optimization.optimizer_master import build_all_portfolios
from Layer3_Portfolio_Generation.portfolio_builder import build_portfolio_returns
from Layer3_Portfolio_Generation.portfolio_compare import compute_performance

import pandas as pd

def main():
    ensure_dirs()
    log("Downloading data...")
    price_map = download_prices(TECH_LIST)
    closing_df = build_closing_df(price_map)

    log("Training LSTM models...")
    predicted_returns_df = pd.DataFrame()
    actual_returns_df = pd.DataFrame()

    for sym in TECH_LIST:
        if sym not in price_map:
            continue
        df = price_map[sym][["Adj Close"]].dropna()
        if df.empty:
            continue
        arr = df["Adj Close"].values.reshape(-1,1)
        try:
            model, scaler, train_len = train_lstm_model(arr)
            preds, y_test = lstm_predict(model, scaler, arr, train_len, LOOKBACK_WINDOW)
            if preds is None:
                continue
            idx = df.index[-len(preds):]
            predicted_returns_df[sym] = preds
            actual_returns_df[sym] = y_test
            predicted_returns_df.index = idx
            actual_returns_df.index = idx
            rmse, mae, r2, mape = compute_basic_metrics(y_test, preds)
            log(f"{sym} RMSE={rmse:.4f}")
        except Exception as e:
            log(f"Error on {sym}: {e}")

    log("Running portfolio optimization...")
    all_weights_df = build_all_portfolios(predicted_returns_df)
    port_rets_df = build_portfolio_returns(predicted_returns_df, all_weights_df)
    perf_df = compute_performance(port_rets_df, rf=RISK_FREE_RATE)

    log("Saving outputs...")
    predicted_returns_df.to_csv("data/processed/predicted_returns.csv")
    actual_returns_df.to_csv("data/processed/actual_returns.csv")
    all_weights_df.to_csv("data/processed/portfolio_weights.csv")
    perf_df.to_csv("data/processed/portfolio_performance.csv")
    log("Done.")

if __name__ == "__main__":
    main()
