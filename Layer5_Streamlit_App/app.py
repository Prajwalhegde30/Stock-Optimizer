# Layer5_Streamlit_App/app.py

import streamlit as st
import pandas as pd
import numpy as np

from utils.config import TECH_LIST, START_DATE, END_DATE, LOOKBACK_WINDOW
from utils.helpers import ensure_dirs
from utils.logger import log

from Layer1_Preprocessing.data_loader import download_prices, build_closing_df
from Layer1_Preprocessing.preprocessing import compute_returns

from Layer1_LSTM.train_lstm import train_lstm_model
from Layer1_LSTM.evaluate_lstm import lstm_predict
from Layer1_LSTM.metrics import compute_basic_metrics, approximate_accuracy

from Layer2_Optimization.optimizer_master import build_all_portfolios
from Layer3_Portfolio_Generation.portfolio_builder import build_portfolio_returns
from Layer3_Portfolio_Generation.portfolio_compare import compute_performance
from Layer3_Portfolio_Generation.portfolio_selector import choose_portfolio_by_risk

st.set_page_config(layout="wide", page_title="LSTM Portfolio Optimizer")

st.title("LSTM-based Stock Forecasting & Portfolio Optimization")

ensure_dirs()

st.sidebar.header("Controls")
selected_stocks = st.sidebar.multiselect("Select stocks", options=TECH_LIST, default=TECH_LIST)
risk_tol = st.sidebar.slider("Risk tolerance", 0.0, 1.0, 0.5)
run_button = st.sidebar.button("Run Full Pipeline")

if run_button:
    with st.spinner("Downloading data..."):
        price_map = download_prices(selected_stocks)
        closing_df = build_closing_df(price_map)

    st.subheader("Sample Prices")
    st.dataframe(closing_df.tail())

    with st.spinner("Training LSTM models..."):
        predicted_returns_df = pd.DataFrame()
        actual_returns_df = pd.DataFrame()
        metrics_list = []
        acc_list = []

        for sym in selected_stocks:
            if sym not in price_map:
                continue
            df = price_map[sym].copy()
            df = df[["Adj Close"]].dropna()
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
                acc = approximate_accuracy(y_test, preds)
                metrics_list.append({"Stock": sym, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape})
                acc_list.append({"Stock": sym, "Accuracy (%)": acc})
            except Exception as e:
                log(f"Error training {sym}: {e}")

        metrics_df = pd.DataFrame(metrics_list)
        acc_df = pd.DataFrame(acc_list).sort_values("Accuracy (%)", ascending=False)

    st.subheader("LSTM Metrics")
    st.dataframe(metrics_df)
    st.subheader("Approximate Accuracy (%)")
    st.dataframe(acc_df)

    with st.spinner("Optimization & Portfolio Construction..."):
        all_weights_df = build_all_portfolios(predicted_returns_df)
        st.subheader("Portfolio Weights (All Methods)")
        st.dataframe(all_weights_df.T)

        port_rets_df = build_portfolio_returns(predicted_returns_df, all_weights_df)
        perf_df = compute_performance(port_rets_df, rf=RISK_FREE_RATE)

    st.subheader("Portfolio Performance")
    st.dataframe(perf_df)

    chosen = choose_portfolio_by_risk(perf_df, risk_tol)
    st.success(f"Selected portfolio strategy for risk {risk_tol:.2f}: {chosen}")

    final_weights = all_weights_df[chosen]
    final_weights = final_weights / final_weights.sum()
    st.subheader("Final Weights (Chosen Strategy)")
    st.dataframe(final_weights)

    cum_df = (1 + port_rets_df).cumprod()
    st.line_chart(cum_df)
else:
    st.info("Set your options and click 'Run Full Pipeline' to start.")
