import streamlit as st
import os
from datetime import date, timedelta
import pandas as pd
import numpy as np
import joblib
from sentiment_analysis import analyze_transcript
from finance_dataset import fetch_prices, add_technicals, add_calendar_features

st.title("Earnings Call Sentiment Analysis and Stock Direction Prediction")

DEFAULT_TICKERS = ["AAPL", "AMD", "AMZN", "ASML", "CSCO", "GOOGL", "INTC", "MSFT", "MU", "NVDA"]

ticker = st.selectbox("Select Ticker", DEFAULT_TICKERS)

transcript = st.text_area("Paste the Earnings Call Transcript", height=400)

earnings_date = st.date_input("Earnings Call Date", value=date.today())

if st.button("Analyze and Predict") and transcript:
    with st.spinner("Analyzing sentiment..."):
        result = analyze_transcript(transcript)

    st.subheader("Sentiment Analysis Insights")
    col1, col2, col3 = st.columns(3)
    col1.metric("VADER Mean", f"{result.vader_compound_mean:.3f}")
    col2.metric("FinBERT Polarity", f"{result.fin_polarity:.3f}" if result.finbert_available else "N/A")
    col3.metric("Positive Ratio", f"{result.pos_sent_ratio:.3f}")

    sentiment_positive = result.vader_compound_mean > 0 or (result.finbert_available and result.fin_polarity > 0)
    sentiment_dir = "Positive" if sentiment_positive else "Negative"
    st.info(f"Overall Sentiment: {sentiment_dir}")

    if result.top_positive:
        with st.expander("Top Positive Sentences"):
            for s in result.top_positive:
                st.write(f"**{s.sentence}** - VADER: {s.vader_compound:.3f}, FinBERT: {s.fin_polarity:.3f}")

    if result.top_negative:
        with st.expander("Top Negative Sentences"):
            for s in result.top_negative:
                st.write(f"**{s.sentence}** - VADER: {s.vader_compound:.3f}, FinBERT: {s.fin_polarity:.3f}")

    # Finance data and prediction
    st.subheader("Stock Data and Prediction")
    end_date = pd.to_datetime(earnings_date) + timedelta(days=1)
    start_date = pd.to_datetime(earnings_date) - timedelta(days=365 * 2)
    prices = fetch_prices([ticker], start=start_date, end=end_date)

    if prices.empty:
        st.error("No price data available.")
    else:
        tech = add_technicals(prices)
        cal = add_calendar_features(tech)
        ds = cal.sort_values(["ticker", "date"]).copy()
        ds["date"] = pd.to_datetime(ds["date"])

        # Add ticker dummies to match training
        all_tickers_sorted = sorted(DEFAULT_TICKERS)
        drop_first_ticker = all_tickers_sorted[0]  # AAPL
        dummy_cols = [f"tkr_{t}" for t in all_tickers_sorted[1:]]
        for col in dummy_cols:
            ds[col] = 0
        if ticker != drop_first_ticker:
            ds[f"tkr_{ticker}"] = 1

        # Feature columns
        base_features = [
            "ret_1d", "ret_3d", "ret_5d", "ret_10d", "vol_10d", "vol_21d",
            "sma_ratio_5_10", "sma_ratio_5_20",
            "rsi_14", "macd", "macd_signal", "macd_hist", "bb_pos", "bb_bw",
            "atr_14", "adx_14", "mom_20", "zscore_20", "vol_z_20",
            "obv",
            "dow_sin", "dow_cos", "month_sin", "month_cos",
        ]
        feature_cols = base_features + dummy_cols

        # Get the row for prediction (last row on or before earnings date)
        mask = ds["date"] <= pd.to_datetime(earnings_date)
        pred_df = ds[mask]
        if pred_df.empty:
            pred_df = ds
        last_row = pred_df.iloc[-1]
        
        # Coerce features to numeric to avoid type issues
        last_row_features = pd.to_numeric(last_row[feature_cols], errors='coerce')
        X_pred = last_row_features.values.reshape(1, -1)

        # Handle NaNs
        if np.isnan(X_pred).any():
            st.warning("Some features contain NaN values. Replacing with 0 for prediction.")
            X_pred = np.nan_to_num(X_pred, nan=0.0)

        # Load pre-trained model
        model_dir = "models_finance"
        rf_path = os.path.join(model_dir, "rf_finance.joblib")
        if os.path.exists(rf_path):
            loaded = joblib.load(rf_path)
            rf_model = loaded["model"]
            pred_class = rf_model.predict(X_pred)[0]
            pred_proba_up = rf_model.predict_proba(X_pred)[0, 1]
            finance_dir = "Up" if pred_class == 1 else "Down"

            col1, col2 = st.columns(2)
            col1.metric("Finance Model Prediction", finance_dir)
            col2.metric("Probability of Up (Finance)", f"{pred_proba_up:.3f}")

            # Combine with sentiment
            sentiment_signal = 1.0 if sentiment_positive else 0.0
            combined_proba = (pred_proba_up + sentiment_signal) / 2
            combined_dir = "Up" if combined_proba > 0.5 else "Down"

            st.subheader("Combined Sentiment + Finance Prediction")
            col3, col4 = st.columns(2)
            col3.metric("Combined Direction", combined_dir)
            col4.metric("Combined Probability of Up", f"{combined_proba:.3f}")
            st.write("*Combined by averaging finance probability and binary sentiment signal.*")
        else:
            st.warning("Model file not found. Please run `stock_direction_model.py` to train and save models first.")

        # Historical price line chart
        st.subheader("Historical Adjusted Close Price")
        chart_df = prices.set_index("date")[["adj_close"]]
        st.line_chart(chart_df)

        # Prediction visualization
        last_close = chart_df["adj_close"].iloc[-1]
        st.write(f"**Last Close:** ${last_close:.2f}")
        if "combined_dir" in locals():
            arrow = "📈 Up" if combined_dir == "Up" else "📉 Down"
            st.success(f"Predicted Next Day Direction: {arrow}")