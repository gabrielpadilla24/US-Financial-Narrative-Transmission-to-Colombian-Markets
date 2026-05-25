#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dataset 4: Colombia Markets (DAILY) - thesis-aligned

Sources (free):
- Yahoo Finance via yfinance:
  - ICOLCAP.CL  (iShares MSCI COLCAP ETF; proxy for COLCAP equity market)
  - USDCOP=X    (USD/COP exchange rate)
- FRED (official/stable):
  - COLIRLTLT01STM   (Colombia 10Y government bond yield, monthly, %)
  - COLIRSTCI01STM   (Colombia overnight interbank rate, monthly, %)

Output:
- colombia_markets_daily.csv

Notes:
- FRED Colombia rates series above are monthly. We forward-fill to daily dates.
- Returns are log returns.
- Volatility is rolling 30 business days std of log returns (equity + FX).
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from dotenv import load_dotenv
from pandas_datareader import data as pdr

load_dotenv()

START = "2019-01-01"
END = None
OUT_PATH = "colombia_markets_daily.csv"

# FRED API key recommended (free). Put in .env as FRED_API_KEY=...
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()
if FRED_API_KEY:
    os.environ["FRED_API_KEY"] = FRED_API_KEY

# --- Yahoo tickers (daily) ---
YF_TICKERS = {
    "colcap_proxy": "ICOLCAP.CL",  # proxy for COLCAP via ETF
    "usdcop": "USDCOP=X",          # USD/COP FX
}

# --- FRED series (monthly) ---
FRED_SERIES = {
    "co_10y_yield": "COLIRLTLT01STM",     # 10Y gov bond yield (%), monthly
    "co_on_interbank": "COLIRSTCI01STM",  # overnight interbank rate (%), monthly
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

    # handle MultiIndex columns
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
    # 1) Yahoo daily data
    yf_data = {}
    for name, ticker in YF_TICKERS.items():
        try:
            yf_data[name] = fetch_yfinance_close(ticker, START, END)
        except Exception as e:
            raise RuntimeError(f"Failed Yahoo pull for {name} ({ticker}): {e}")

    # 2) FRED monthly rates
    fred_data = {}
    for name, series_id in FRED_SERIES.items():
        s = try_fetch_fred(series_id, START, END)
        if s is not None:
            fred_data[name] = s

    # 3) Base daily frame: use business days union of equity+fx dates
    # Use the intersection later if you want strict alignment.
    df = pd.DataFrame()
    df["colcap_close"] = yf_data["colcap_proxy"]
    df["usdcop_close"] = yf_data["usdcop"]

    df = df.sort_index()
    df.index.name = "date"

    # Keep days where at least FX exists (FX usually more continuous); equity is trading-day.
    # For econometrics later, you can inner-join on shared days with US dataset anyway.
    df = df[df["usdcop_close"].notna()].copy()

    # 4) Add monthly rates and forward-fill to daily
    for name, s in fred_data.items():
        df[name] = s

    # Forward-fill monthly rates to all daily rows
    monthly_cols = [c for c in ["co_10y_yield", "co_on_interbank"] if c in df.columns]
    if monthly_cols:
        df[monthly_cols] = df[monthly_cols].ffill()

    # 5) Derived variables
    # Equity returns/vol
    df["colcap_ret"] = log_return(df["colcap_close"])
    df["colcap_vol_30d"] = df["colcap_ret"].rolling(30).std()

    # FX returns/vol
    df["usdcop_ret"] = log_return(df["usdcop_close"])
    df["usdcop_vol_30d"] = df["usdcop_ret"].rolling(30).std()

    # Rates changes (percentage points)
    if "co_10y_yield" in df.columns:
        df["co_10y_change"] = df["co_10y_yield"] - df["co_10y_yield"].shift(1)
    if "co_on_interbank" in df.columns:
        df["co_on_interbank_change"] = df["co_on_interbank"] - df["co_on_interbank"].shift(1)

    # 6) Keep thesis-ready columns
    keep = [
        "colcap_close", "colcap_ret", "colcap_vol_30d",
        "usdcop_close", "usdcop_ret", "usdcop_vol_30d",
        "co_10y_yield", "co_10y_change",
        "co_on_interbank", "co_on_interbank_change",
    ]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()

    # 7) Save
    out.to_csv(OUT_PATH)
    print("✅ Saved:", OUT_PATH)
    print("Rows:", len(out), "| Columns:", len(out.columns))
    print(out.tail(5))

    # 8) Sanity checks
    if out["colcap_close"].isna().all():
        print("⚠️ COLCAP proxy missing entirely. Consider alternate ticker.")
    if out["usdcop_close"].isna().all():
        print("⚠️ USDCOP missing entirely. Consider alternate ticker (COP=X).")

if __name__ == "__main__":
    main()