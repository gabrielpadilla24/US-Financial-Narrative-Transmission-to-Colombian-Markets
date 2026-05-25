#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build Dataset 3: US Financial Markets (DAILY) - Thesis-ready (v2)

Sources (free):
- FRED (official/stable): 2Y, 10Y yields, Brent oil, Fed Funds, Trade-weighted USD, (optional) MOVE
- Yahoo Finance via yfinance: SPY (S&P500 proxy), VIX, (optional) DXY

Output:
- us_markets_daily.csv
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from dotenv import load_dotenv
from pandas_datareader import data as pdr

load_dotenv()

# --- Config ---
START = "2019-01-01"   # adjust if needed
END = None            # None = today
OUT_PATH = "us_markets_daily.csv"

# FRED API key recommended (free). Put in .env as FRED_API_KEY=...
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
if FRED_API_KEY:
    os.environ["FRED_API_KEY"] = FRED_API_KEY

# --- Yahoo tickers (free) ---
YF_TICKERS = {
    "sp500": "SPY",   # proxy S&P500
    "vix": "^VIX",    # VIX
    "dxy": "DX-Y.NYB" # optional, may fail sometimes
}

# --- FRED series (free + stable) ---
FRED_SERIES = {
    "us2y_yield": "DGS2",           # 2Y yield (%)
    "us10y_yield": "DGS10",         # 10Y yield (%)
    "brent_close": "DCOILBRENTEU",  # Brent oil (USD/barrel)
    "fedfunds": "FEDFUNDS",         # effective Fed Funds target rate (%)
    "tw_dollar_close": "DTWEXBGS",  # Broad trade-weighted USD index
    # Optional bond vol index (may or may not exist in FRED depending on access/series)
    "move_index": "MOVE",           # if fails, script will skip
}

def log_return(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    return np.log(s / s.shift(1))

def fetch_yfinance_close(ticker: str, start: str, end=None) -> pd.Series:
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
        actions=False,
        group_by="column",
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned empty for ticker: {ticker}")

    # handle MultiIndex case
    if isinstance(df.columns, pd.MultiIndex):
        close = df[("Close", ticker)]
    else:
        close = df["Close"]

    close.name = ticker
    return close

def fetch_fred_series(series_id: str, start: str, end=None) -> pd.Series:
    s = pdr.DataReader(series_id, "fred", start, end)
    return s.iloc[:, 0].rename(series_id)

def try_fetch_fred(series_id: str, start: str, end=None) -> pd.Series | None:
    try:
        return fetch_fred_series(series_id, start, end)
    except Exception as e:
        print(f"⚠️ Skipping FRED series {series_id} due to error: {e}")
        return None

def main():
    # 1) Yahoo pulls
    yf_data = {}
    for name, ticker in YF_TICKERS.items():
        try:
            yf_data[name] = fetch_yfinance_close(ticker, START, END)
        except Exception as e:
            print(f"⚠️ Skipping Yahoo {name} ({ticker}) due to error: {e}")

    if "sp500" not in yf_data:
        raise RuntimeError("SPY data missing; cannot build US markets dataset. (yfinance download failed)")

    # 2) FRED pulls (with optional series)
    fred_data = {}
    for name, series_id in FRED_SERIES.items():
        s = try_fetch_fred(series_id, START, END)
        if s is not None:
            fred_data[name] = s

    # 3) Assemble base frame (index by date)
    df = pd.DataFrame()
    df["sp500_close"] = yf_data["sp500"]
    if "vix" in yf_data:
        df["vix_close"] = yf_data["vix"]
    if "dxy" in yf_data:
        df["dxy_close"] = yf_data["dxy"]

    # Add FRED series
    for name, s in fred_data.items():
        df[name] = s

    df = df.sort_index()
    df.index.name = "date"

    # 4) Align to trading days using SPY dates
    df = df[df["sp500_close"].notna()].copy()

    # 5) Derived variables
    df["sp500_ret"] = log_return(df["sp500_close"])
    df["sp500_vol_30d"] = df["sp500_ret"].rolling(30).std()

    if "vix_close" in df.columns:
        df["vix_change"] = df["vix_close"] - df["vix_close"].shift(1)

    # Yields: use daily change in percentage points
    if "us2y_yield" in df.columns:
        df["us2y_change"] = df["us2y_yield"] - df["us2y_yield"].shift(1)
    if "us10y_yield" in df.columns:
        df["us10y_change"] = df["us10y_yield"] - df["us10y_yield"].shift(1)

    # Yield spread 10Y - 2Y
    if "us10y_yield" in df.columns and "us2y_yield" in df.columns:
        df["yield_spread_10y2y"] = df["us10y_yield"] - df["us2y_yield"]

    # Dollar indices returns
    if "dxy_close" in df.columns:
        df["dxy_ret"] = log_return(df["dxy_close"])

    if "tw_dollar_close" in df.columns:
        df["tw_dollar_ret"] = log_return(df["tw_dollar_close"])

    # Oil return
    if "brent_close" in df.columns:
        df["brent_ret"] = log_return(df["brent_close"])

    # 6) Keep thesis-ready columns (only those present)
    keep = [
        # Equity
        "sp500_close", "sp500_ret", "sp500_vol_30d",
        # Volatility
        "vix_close", "vix_change",
        # Rates
        "us2y_yield", "us2y_change",
        "us10y_yield", "us10y_change",
        "yield_spread_10y2y",
        "fedfunds",
        "move_index",
        # Dollar
        "dxy_close", "dxy_ret",
        "tw_dollar_close", "tw_dollar_ret",
        # Oil
        "brent_close", "brent_ret",
    ]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()

    # 7) Save
    out.to_csv(OUT_PATH)
    print("✅ Saved:", OUT_PATH)
    print("Rows:", len(out), "| Columns:", len(out.columns))
    print(out.tail(5))

    # Quick sanity check
    missing_core = [c for c in ["sp500_ret", "us2y_yield", "us10y_yield", "brent_ret"] if c not in out.columns]
    if missing_core:
        print("\n⚠️ Missing some core columns:", missing_core)
        print("Make sure your FRED_API_KEY is set and series are available.")

if __name__ == "__main__":
    main()