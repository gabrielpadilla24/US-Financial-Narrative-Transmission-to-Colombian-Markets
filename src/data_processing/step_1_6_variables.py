"""
Step 1.6 -- Derived Financial Variables & Outlier Flagging
Thesis: US Financial Narrative Transmission to Colombian Markets
Author: Gabriel Padilla
"""

import numpy as np
import pandas as pd
from math import sqrt

MASTER  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/calendar_master.csv"
OUT_RPT = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/step_1_6_variables_report.txt"

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading calendar_master.csv ...")
df = pd.read_csv(MASTER, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)
print(f"  {len(df):,} rows x {len(df.columns)} columns")

# Cast numeric columns
RETURN_COLS = ["sp500_ret","colcap_ret","usdcop_ret","dxy_ret","brent_ret",
               "us2y_change","us10y_change","vix_change",
               "co_10y_change","co_on_interbank_change","tw_dollar_ret"]
PRICE_COLS  = ["sp500_close","colcap_close","usdcop_close","vix_close",
               "us2y_yield","us10y_yield","yield_spread_10y2y","fedfunds",
               "dxy_close","tw_dollar_close","brent_close",
               "co_10y_yield","co_on_interbank","colcap_vol_30d",
               "sp500_vol_30d","usdcop_vol_30d"]

for col in RETURN_COLS + PRICE_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

co_holiday = df["co_holiday_fill"].astype(str) == "1"

# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 -- ROLLING VOLATILITIES
# ══════════════════════════════════════════════════════════════════════════════
print("\nTask 1: Recomputing rolling 30-day volatilities ...")
ANNUALISE = sqrt(252)

# sp500 — no holiday gaps, simple rolling
df["sp500_vol_30d"] = (
    df["sp500_ret"]
      .rolling(30, min_periods=20)
      .std()
    * ANNUALISE
)

# Colombia return series: mask co_holiday_fill rows before rolling,
# compute on actual-trade days only, then forward-fill into holiday gaps
for ret_col, vol_col in [("colcap_ret", "colcap_vol_30d"),
                          ("usdcop_ret", "usdcop_vol_30d")]:
    # Replace holiday-fill rows with NaN so they are skipped in rolling window
    ret_clean = df[ret_col].copy()
    ret_clean[co_holiday] = np.nan

    vol = (
        ret_clean
          .rolling(30, min_periods=20)
          .std()
        * ANNUALISE
    )
    # Forward-fill vol into holiday gaps (carry last known vol forward)
    vol = vol.ffill()
    df[vol_col] = vol

# Quick check
print(f"  sp500_vol_30d  NaN: {df['sp500_vol_30d'].isna().sum()}")
print(f"  colcap_vol_30d NaN: {df['colcap_vol_30d'].isna().sum()}")
print(f"  usdcop_vol_30d NaN: {df['usdcop_vol_30d'].isna().sum()}")

# Sample vol at key macro dates
vol_check_dates = ["2020-03-16","2022-03-07","2023-03-13","2024-12-31"]
print("\n  Vol spot checks (annualised):")
print(f"  {'Date':<12} {'SP500':>10} {'COLCAP':>10} {'USDCOP':>10}")
for d in vol_check_dates:
    r = df[df["date"] == d]
    if not r.empty:
        print(f"  {d:<12}"
              f"  {r['sp500_vol_30d'].values[0]:>9.4f}"
              f"  {r['colcap_vol_30d'].values[0]:>9.4f}"
              f"  {r['usdcop_vol_30d'].values[0]:>9.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 -- YIELD SPREAD VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════
print("\nTask 2: Recomputing yield_spread_10y2y ...")
df["yield_spread_10y2y"] = df["us10y_yield"] - df["us2y_yield"]

spread_valid = df[["date","yield_spread_10y2y"]].dropna()
first5 = spread_valid.head(5)
last5  = spread_valid.tail(5)
inv_rows = df[df["yield_spread_10y2y"] < 0][["date","yield_spread_10y2y"]]
print(f"  Total spread observations   : {spread_valid.shape[0]:,}")
print(f"  Inverted yield curve days   : {len(inv_rows):,}")
if not inv_rows.empty:
    print(f"  Inversion period            : "
          f"{inv_rows['date'].min().date()} -> {inv_rows['date'].max().date()}")
print(f"\n  First 5 spread values:")
for _, row in first5.iterrows():
    print(f"    {row['date'].date()}  {row['yield_spread_10y2y']:+.4f}")
print(f"\n  Last 5 spread values:")
for _, row in last5.iterrows():
    print(f"    {row['date'].date()}  {row['yield_spread_10y2y']:+.4f}")

# Min spread (peak inversion) and recovery date
if not inv_rows.empty:
    min_idx = df["yield_spread_10y2y"].idxmin()
    print(f"\n  Peak inversion: {df.loc[min_idx,'date'].date()} "
          f"  spread = {df.loc[min_idx,'yield_spread_10y2y']:+.4f}%")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 -- OUTLIER FLAGGING
# ══════════════════════════════════════════════════════════════════════════════
print("\nTask 3: Flagging outliers (rolling 252-day, threshold 3.5σ) ...")
OUTLIER_COLS = ["sp500_ret","colcap_ret","usdcop_ret","dxy_ret","brent_ret"]
THRESHOLD    = 3.5

outlier_summary = {}   # col -> list of (date, value)

for col in OUTLIER_COLS:
    series = df[col].copy()
    # For Colombian series, exclude holiday-fill rows from the rolling stats
    if col in ("colcap_ret","usdcop_ret"):
        series_for_stats = series.copy()
        series_for_stats[co_holiday] = np.nan
    else:
        series_for_stats = series

    roll_mean = series_for_stats.rolling(252, min_periods=60).mean()
    roll_std  = series_for_stats.rolling(252, min_periods=60).std()

    z_score = (series - roll_mean).abs() / roll_std
    flag_col = col.replace("_ret", "_ret_outlier")
    df[flag_col] = (z_score > THRESHOLD) & series.notna()

    # Collect flagged dates
    flagged = df[df[flag_col] == True][["date", col]].copy()
    outlier_summary[col] = [(r["date"].date(), r[col])
                            for _, r in flagged.iterrows()]
    print(f"\n  {col}: {len(outlier_summary[col])} outliers flagged")
    for dt, val in outlier_summary[col]:
        print(f"    {dt}  {val:+.6f}  ({val*100:+.2f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 -- NaN AUDIT
# ══════════════════════════════════════════════════════════════════════════════
print("\nTask 4: Final NaN audit ...")

# Expected NaN reasons
def classify_nan(col, n_nan, df, co_holiday):
    n = len(df)
    if n_nan == 0:
        return "OK-expected", "no NaN"

    # First-row returns
    first_row_ret  = ["sp500_ret","dxy_ret","vix_change","brent_ret",
                      "us2y_change","us10y_change","tw_dollar_ret"]
    # First ~30 rows for vol series
    first_30_vol   = ["sp500_vol_30d","colcap_vol_30d","usdcop_vol_30d"]
    # Holiday-fill return/vol cols
    co_holiday_n   = int(co_holiday.sum())
    co_return_cols = ["colcap_ret","usdcop_ret","colcap_vol_30d","usdcop_vol_30d",
                      "co_10y_change","co_on_interbank_change","usdcop_vol_30d"]
    fomc_non_stmt  = ["fomc_rate_decision"]

    if col in fomc_non_stmt:
        # ~1702 expected
        expected = n - 58
        if abs(n_nan - expected) <= 5:
            return "OK-expected", f"non-statement days ({n_nan:,})"
        return "WARNING", f"expected ~{expected}, got {n_nan}"

    if col in first_30_vol:
        # Up to 29 NaN for warmup
        if n_nan <= 35:
            return "OK-expected", f"rolling warmup ({n_nan} rows)"
        return "WARNING", f"{n_nan} > expected warmup"

    if col in first_row_ret:
        if n_nan <= 5:
            return "OK-expected", "first-row pct-change"
        # Some cols have data gaps too
        if n_nan <= 55:
            return "OK-expected", f"first-row + data gaps ({n_nan})"
        return "WARNING", f"unexpected {n_nan} NaN"

    if col in ("colcap_ret","usdcop_ret"):
        # co_holiday days (122) + first row = ~123
        if n_nan <= 130:
            return "OK-expected", f"co_holiday days + first row ({n_nan})"
        return "WARNING", f"{n_nan} > expected ~123"

    if col in ("co_10y_change","co_on_interbank_change"):
        # holiday-fill rows + sparse data
        if n_nan <= 160:
            return "OK-expected", f"holiday gaps + sparse data ({n_nan})"
        return "WARNING", f"unexpected {n_nan} NaN"

    if col in ("co_10y_yield","co_on_interbank"):
        if n_nan <= 25:
            return "OK-expected", f"sparse early data ({n_nan})"
        return "WARNING", f"unexpected {n_nan} NaN"

    if col in ("us2y_yield","us10y_yield","yield_spread_10y2y"):
        if n_nan <= 15:
            return "OK-expected", f"sparse data gaps ({n_nan})"
        return "WARNING", f"unexpected {n_nan} NaN"

    if col in ("tw_dollar_close",):
        if n_nan == 0:
            return "OK-expected", "filled in fix"
        return "WARNING", f"should be 0 after fix"

    if col in ("tw_dollar_ret",):
        if n_nan <= 2:
            return "OK-expected", "first-row only"
        return "WARNING", f"unexpected {n_nan} NaN"

    if col in ("brent_ret","brent_close"):
        if n_nan <= 60:
            return "OK-expected", f"data gaps ({n_nan})"
        return "WARNING", f"unexpected {n_nan} NaN"

    if col in ("fedfunds",):
        if n_nan == 0:
            return "OK-expected", "fully filled"
        return "WARNING", f"should be 0 after fix, got {n_nan}"

    if n_nan == 0:
        return "OK-expected", "no NaN"
    return "WARNING", f"unexpected {n_nan} NaN"

# Columns to audit (skip outlier flag cols and non-numeric)
AUDIT_COLS = [c for c in df.columns
              if c not in ("date","co_holiday_fill","fomc_flag",
                           "fomc_is_statement")
              and not c.endswith("_outlier")]

audit_rows = []
warnings   = []
for col in AUDIT_COLS:
    n_nan = int(df[col].isna().sum()) if df[col].dtype != object else \
            int((df[col] == "").sum() + df[col].isna().sum())
    pct   = n_nan / len(df) * 100
    status, reason = classify_nan(col, n_nan, df, co_holiday)
    audit_rows.append((col, n_nan, pct, status, reason))
    if status == "WARNING":
        warnings.append((col, n_nan, reason))

print(f"\n  {'Column':<28} {'NaN':>6} {'%':>6}  {'Status':<14} Reason")
print("  " + "-" * 85)
for col, n_nan, pct, status, reason in audit_rows:
    warn_marker = " <-- WARNING" if status == "WARNING" else ""
    print(f"  {col:<28} {n_nan:>6,} {pct:>5.1f}%  {status:<14} {reason}{warn_marker}")

if warnings:
    print(f"\n  *** {len(warnings)} WARNING(s) found ***")
    for col, n, reason in warnings:
        print(f"    {col}: {reason}")
else:
    print(f"\n  All columns: status OK-expected. No unexpected NaN found.")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 -- SAVE
# ══════════════════════════════════════════════════════════════════════════════
print(f"\nTask 5: Overwriting calendar_master.csv ...")
# Convert bool outlier cols to int (0/1) for clean CSV
for col in OUTLIER_COLS:
    flag_col = col.replace("_ret","_ret_outlier")
    df[flag_col] = df[flag_col].astype(int)

# Save — preserve string formatting for key columns
df["date"] = df["date"].dt.strftime("%Y-%m-%d")
df.to_csv(MASTER, index=False)
print(f"  Written: {len(df):,} rows x {len(df.columns)} columns")

# ── Build report ──────────────────────────────────────────────────────────────
lines = [
    "=" * 68,
    "  STEP 1.6 -- DERIVED VARIABLES & OUTLIER FLAGGING REPORT",
    "=" * 68,
    "",
    "-- TASK 1: ROLLING 30-DAY VOLATILITIES (annualised) ------------------",
    "  Method: 30-day rolling std of daily returns * sqrt(252)",
    "  min_periods=20 to avoid excessive warmup NaN",
    "  Colombian vol: holiday-fill days masked before rolling, then ffilled",
    "",
    f"  {'Series':<18} {'NaN (warmup)':>14} {'Spot check 2020-03-16':>22}",
]
for ret_col, vol_col in [("sp500_ret","sp500_vol_30d"),
                          ("colcap_ret","colcap_vol_30d"),
                          ("usdcop_ret","usdcop_vol_30d")]:
    n_nan = int(df[vol_col].isna().sum())
    r = df[df["date"] == "2020-03-16"]
    v = f"{r[vol_col].values[0]:.4f}" if not r.empty and not pd.isna(r[vol_col].values[0]) else "N/A"
    lines.append(f"  {vol_col:<18} {n_nan:>14,} {v:>22}")

lines += [
    "",
    "-- TASK 2: YIELD SPREAD --------------------------------------------------",
    f"  Recomputed: yield_spread_10y2y = us10y_yield - us2y_yield",
    f"  Valid observations  : {spread_valid.shape[0]:,}",
    f"  Inverted curve days : {len(inv_rows):,}",
]
if not inv_rows.empty:
    min_idx = df["yield_spread_10y2y"].idxmin()
    lines.append(f"  Inversion period    : "
                 f"{inv_rows['date'].min().date()} -> {inv_rows['date'].max().date()}")
    lines.append(f"  Peak inversion      : "
                 f"{df.loc[min_idx,'date']}  {df.loc[min_idx,'yield_spread_10y2y']:+.4f}%")

lines += ["", "  First 5 spread values:"]
for _, row in first5.iterrows():
    lines.append(f"    {str(row['date'].date()):<12}  {row['yield_spread_10y2y']:+.4f}%")
lines += ["", "  Last 5 spread values:"]
for _, row in last5.iterrows():
    lines.append(f"    {str(row['date'].date()):<12}  {row['yield_spread_10y2y']:+.4f}%")

lines += [
    "",
    "-- TASK 3: OUTLIER FLAGS (rolling 252-day, threshold 3.5 sigma) ----------",
    f"  {'Series':<18} {'Outliers':>10}  Dates and values",
]
for col, flagged in outlier_summary.items():
    lines.append(f"\n  {col}  ({len(flagged)} outliers)")
    if flagged:
        for dt, val in flagged:
            lines.append(f"    {dt}  {val:+.6f}  ({val*100:+.2f}%)")
    else:
        lines.append("    (none)")

lines += [
    "",
    "-- TASK 4: NaN AUDIT -----------------------------------------------------",
    f"  {'Column':<28} {'NaN':>6} {'%':>6}  {'Status':<14} Reason",
    "  " + "-" * 80,
]
for col, n_nan, pct, status, reason in audit_rows:
    lines.append(f"  {col:<28} {n_nan:>6,} {pct:>5.1f}%  {status:<14} {reason}")

if warnings:
    lines.append(f"\n  *** {len(warnings)} WARNING(s) ***")
    for col, n, reason in warnings:
        lines.append(f"    {col}: {reason}")
else:
    lines.append(f"\n  AUDIT RESULT: All NaN values are expected. No warnings.")

lines += [
    "",
    "-- TASK 5: OUTPUT ---------------------------------------------------------",
    f"  calendar_master.csv  : {len(df):,} rows x {len(df.columns)} columns",
    f"  New columns added    : sp500_vol_30d (recomputed), colcap_vol_30d",
    f"                         (recomputed), usdcop_vol_30d (recomputed),",
    f"                         yield_spread_10y2y (recomputed),",
    f"                         sp500_ret_outlier, colcap_ret_outlier,",
    f"                         usdcop_ret_outlier, dxy_ret_outlier,",
    f"                         brent_ret_outlier",
    "",
    "-- NEXT STEP --------------------------------------------------------------",
    "  Step 2.1: FinBERT sentiment scoring pipeline",
    "    corpus_clean.csv -> daily sentiment score (Guardian)",
    "    fomc_paragraphs.csv -> daily sentiment score (FOMC)",
    "    Merge onto calendar_master.csv by date",
    "",
    "=" * 68,
]

report_text = "\n".join(lines)
print("\n" + report_text)

with open(OUT_RPT, "w", encoding="utf-8") as fh:
    fh.write(report_text + "\n")

print(f"\nReport -> {OUT_RPT}")
print(f"Done. calendar_master.csv: {len(df):,} rows x {len(df.columns)} columns.")
