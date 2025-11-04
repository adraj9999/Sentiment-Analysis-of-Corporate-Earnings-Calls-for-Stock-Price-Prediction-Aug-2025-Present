# finance_dataset.py
from __future__ import annotations

import os
import argparse
from datetime import datetime, timedelta, date
from typing import List, Tuple, Union
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

DEFAULT_TICKERS = ["AAPL","AMD","AMZN","ASML","CSCO","GOOGL","INTC","MSFT","MU","NVDA"]
DEFAULT_START = "2016-01-01"
DEFAULT_END = date.today().isoformat()

# ---------------------------
# Fetch prices
# ---------------------------
def _normalize_tickers(tickers: List[str]) -> List[str]:
    out = []
    for t in tickers:
        if not isinstance(t, str):
            continue
        t = t.strip().upper()
        if t:
            out.append(t)
    return sorted(list(set(out)))

def fetch_prices(
    tickers: List[str],
    start: Union[str, datetime],
    end: Union[str, datetime],
    auto_adjust: bool = False
) -> pd.DataFrame:
    tickers = _normalize_tickers(tickers)
    if not tickers:
        return pd.DataFrame()

    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)

    data = yf.download(
        tickers=tickers,
        start=start_dt,
        end=end_dt + timedelta(days=2),
        group_by="ticker",
        auto_adjust=auto_adjust,
        threads=True,
        progress=False
    )
    if data is None or len(data) == 0:
        return pd.DataFrame()

    frames = []
    if len(tickers) == 1:
        t = tickers[0]
        df = data.copy()
        # Fixed: handle MultiIndex columns for single ticker with group_by
        df.columns = [field.lower().replace(" ", "_") for _, field in df.columns]
        if "adj_close" not in df.columns and "close" in df.columns:
            df["adj_close"] = df["close"]
        df["ticker"] = t
        df["date"] = pd.to_datetime(df.index).tz_localize(None)
        frames.append(df.reset_index(drop=True))
    else:
        for t in data.columns.levels[0]:
            df = data[t].copy()
            if df is None or df.empty:
                continue
            df.columns = [c.lower().replace(" ", "_") for c in df.columns]
            if "adj_close" not in df.columns and "close" in df.columns:
                df["adj_close"] = df["close"]
            df["ticker"] = t
            df["date"] = pd.to_datetime(df.index).tz_localize(None)
            frames.append(df.reset_index(drop=True))

    prices = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    for c in ["open","high","low","close","adj_close","volume"]:
        if c not in prices.columns:
            prices[c] = np.nan
    prices = prices.dropna(subset=["adj_close"])
    prices = prices[["ticker","date","open","high","low","close","adj_close","volume"]]
    prices = prices.sort_values(["ticker","date"]).reset_index(drop=True)
    return prices

# ---------------------------
# Technical indicators
# ---------------------------
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up, index=series.index).ewm(alpha=1/period, adjust=False).mean()
    roll_down = pd.Series(down, index=series.index).ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    rsi_vals = 100 - (100 / (1 + rs))
    return rsi_vals.fillna(50.0)

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr_val = tr.ewm(alpha=1/period, adjust=False).mean()
    return atr_val

def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = atr(high, low, close, period=1)  # TR raw
    tr_n = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1/period, adjust=False).mean() / tr_n.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1/period, adjust=False).mean() / tr_n.replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    adx_val = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx_val

def add_technicals(prices: pd.DataFrame) -> pd.DataFrame:
    if prices is None or prices.empty:
        return prices
    df = prices.sort_values(["ticker","date"]).copy()

    def _calc(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        adj = g["adj_close"].astype(float)
        high = g["high"].astype(float)
        low = g["low"].astype(float)
        close = g["close"].astype(float)
        vol = g["volume"].astype(float)

        # Returns and vol
        g["ret_1d"] = adj.pct_change(1)
        g["ret_3d"] = adj.pct_change(3)
        g["ret_5d"] = adj.pct_change(5)
        g["ret_10d"] = adj.pct_change(10)
        g["vol_10d"] = g["ret_1d"].rolling(10, min_periods=3).std()
        g["vol_21d"] = g["ret_1d"].rolling(21, min_periods=5).std()

        # Moving avgs
        g["sma_5"] = adj.rolling(5, min_periods=1).mean()
        g["sma_10"] = adj.rolling(10, min_periods=1).mean()
        g["sma_20"] = adj.rolling(20, min_periods=5).mean()
        g["sma_ratio_5_10"] = g["sma_5"] / g["sma_10"].replace(0, np.nan)
        g["sma_ratio_5_20"] = g["sma_5"] / g["sma_20"].replace(0, np.nan)

        # RSI, MACD
        g["rsi_14"] = rsi(adj, 14)
        macd_line, signal_line, hist = macd(adj, 12, 26, 9)
        g["macd"] = macd_line
        g["macd_signal"] = signal_line
        g["macd_hist"] = hist

        # Bollinger %b & bandwidth
        mean20 = adj.rolling(20, min_periods=5).mean()
        std20 = adj.rolling(20, min_periods=5).std()
        upper = mean20 + 2 * std20
        lower = mean20 - 2 * std20
        g["bb_pos"] = ((adj - lower) / (upper - lower)).clip(0, 1)
        g["bb_bw"] = ((upper - lower) / mean20).replace([np.inf, -np.inf], np.nan)

        # ATR/ADX
        g["atr_14"] = atr(high, low, close, 14)
        g["adx_14"] = adx(high, low, close, 14)

        # Momentum and z-scores
        g["mom_20"] = adj.pct_change(20)
        g["zscore_20"] = ((adj - mean20) / std20).replace([np.inf, -np.inf], np.nan)
        g["vol_z_20"] = (vol - vol.rolling(20, min_periods=5).mean()) / vol.rolling(20, min_periods=5).std()

        # OBV (on-balance volume)
        sign = np.sign(adj.diff()).fillna(0)
        g["obv"] = (sign * vol).cumsum()

        return g

    df = df.groupby("ticker", group_keys=False).apply(_calc)
    return df

# ---------------------------
# Labels & calendar
# ---------------------------
def add_future_return_label(prices: pd.DataFrame, horizon: int = 1, offset: int = 0) -> pd.DataFrame:
    if prices is None or prices.empty:
        return prices
    df = prices.sort_values(["ticker","date"]).copy()
    def _lab(g: pd.DataFrame) -> pd.DataFrame:
        adj = g["adj_close"].astype(float)
        start = adj.shift(-offset)
        end = adj.shift(-(offset + horizon))
        g["ret_target"] = (end - start) / start
        return g
    df = df.groupby("ticker", group_keys=False).apply(_lab)
    return df

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["dow"] = d["date"].dt.weekday  # 0-6
    d["month"] = d["date"].dt.month  # 1-12
    # cyclical encoding
    d["dow_sin"] = np.sin(2 * np.pi * d["dow"] / 7)
    d["dow_cos"] = np.cos(2 * np.pi * d["dow"] / 7)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    return d

# ---------------------------
# Build dataset
# ---------------------------
def build_finance_dataset(
    tickers: List[str],
    start: Union[str, datetime] = DEFAULT_START,
    end: Union[str, datetime] = DEFAULT_END,
    horizon: int = 1,
    offset: int = 0
) -> pd.DataFrame:
    prices = fetch_prices(tickers, start=start, end=end)
    if prices.empty:
        raise RuntimeError("No price data fetched. Check tickers and date range.")

    prices = add_technicals(prices)
    prices = add_future_return_label(prices, horizon=horizon, offset=offset)
    prices = add_calendar_features(prices)

    # Base dataset with meta & labels
    ds = prices.copy()
    ds["y_reg"] = ds["ret_target"]
    ds["y_class"] = (ds["y_reg"] > 0).astype(int)

    # One-hot ticker
    ticker_dummies = pd.get_dummies(ds["ticker"], prefix="tkr", drop_first=True)
    ds = pd.concat([ds, ticker_dummies], axis=1)

    # Select final columns
    feature_cols = [
        # Returns & vol
        "ret_1d","ret_3d","ret_5d","ret_10d","vol_10d","vol_21d",
        # MAs & ratios
        "sma_ratio_5_10","sma_ratio_5_20",
        # RSI/MACD/Bollinger
        "rsi_14","macd","macd_signal","macd_hist","bb_pos","bb_bw",
        # ATR/ADX/Momentum/Z
        "atr_14","adx_14","mom_20","zscore_20","vol_z_20",
        # OBV
        "obv",
        # Calendar
        "dow_sin","dow_cos","month_sin","month_cos",
    ] + list(ticker_dummies.columns)

    meta_cols = ["ticker","date","adj_close"]
    label_cols = ["y_reg","y_class"]

    # Drop rows with NaNs in features/labels
    keep_cols = meta_cols + feature_cols + label_cols
    ds = ds[keep_cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    ds.attrs["feature_cols"] = feature_cols  # helpful when loading later
    return ds

# ---------------------------
# CLI
# ---------------------------
def _cli():
    parser = argparse.ArgumentParser(description="Build finance-only dataset with engineered features and labels.")
    parser.add_argument("--tickers", default=",".join(DEFAULT_TICKERS), help="Comma-separated tickers")
    parser.add_argument("--start", default=DEFAULT_START, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=DEFAULT_END, help="End date (YYYY-MM-DD)")
    parser.add_argument("--horizon", type=int, default=1, help="Return horizon in trading days for label")
    parser.add_argument("--offset", type=int, default=0, help="Start offset days (0: t->t+1; 1: t+1->t+2)")
    parser.add_argument("--out", default="data/finance_dataset.csv", help="Path to save dataset CSV")
    args = parser.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    ds = build_finance_dataset(tickers, start=args.start, end=args.end, horizon=args.horizon, offset=args.offset)
    os.makedirs(os.path.dirname(args.out), exist_ok=True) if os.path.dirname(args.out) else None
    ds.to_csv(args.out, index=False)
    print(f"Saved dataset to {args.out} — rows={len(ds)}, features={len(ds.attrs.get('feature_cols', []))}")

if __name__ == "__main__":
    _cli()