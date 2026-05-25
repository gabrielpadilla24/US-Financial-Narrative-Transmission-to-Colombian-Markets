"""
Step 3.2 — Correlation Analysis & Variable Relevance Screening
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv("Data Clean & Preprocessing/master_sentiment_daily.csv",
                 parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}\n")

# ─────────────────────────────────────────────
# 1. BUILD WORKING DATAFRAME
# ─────────────────────────────────────────────
DIFF_VARS = ["us10y_yield", "us2y_yield", "yield_spread_10y2y",
             "fedfunds", "co_10y_yield", "co_on_interbank"]

wdf = df[["date"]].copy()

# Add as-is variables
AS_IS = [
    "sp500_ret", "sp500_vol_30d", "vix_close", "vix_change",
    "dxy_ret", "brent_ret",
    "colcap_ret", "colcap_vol_30d", "usdcop_ret", "usdcop_vol_30d",
    "sent_mean", "sent_neg_ratio", "sent_std",
    "sent_shock_intensity", "fomc_doc_hawkish", "sent_shock_dummy",
    "us10y_change", "us2y_change", "co_10y_change", "co_on_interbank_change",
]
for v in AS_IS:
    if v in df.columns:
        wdf[v] = df[v]

# Add differenced variables
for v in DIFF_VARS:
    if v in df.columns:
        wdf[f"{v}_diff"] = df[v].diff()

print("Working dataframe columns:")
print([c for c in wdf.columns if c != "date"])
print(f"Shape: {wdf.shape}\n")

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
ALPHA_RELEV  = 0.10
ALPHA_STRONG = 0.05
R_RELEV      = 0.05
R_STRONG     = 0.08

def pearson_pair(x, y):
    """Pearson r and p-value on aligned, non-NaN pairs."""
    mask = x.notna() & y.notna()
    n = mask.sum()
    if n < 10:
        return np.nan, np.nan, n
    r, p = stats.pearsonr(x[mask], y[mask])
    return round(r, 4), round(p, 4), int(n)

def spearman_pair(x, y):
    """Spearman r and p-value on aligned, non-NaN pairs."""
    mask = x.notna() & y.notna()
    n = mask.sum()
    if n < 10:
        return np.nan, np.nan, n
    r, p = stats.spearmanr(x[mask], y[mask])
    return round(r, 4), round(p, 4), int(n)

def flag(r, p):
    if pd.isna(r) or pd.isna(p):
        return ""
    if abs(r) >= R_STRONG and p < ALPHA_STRONG:
        return "STRONG"
    if abs(r) >= R_RELEV and p < ALPHA_RELEV:
        return "RELEVANT"
    return ""

def print_corr_row(label, r, p, n, indent=4):
    if pd.isna(r):
        print(f"{' '*indent}{label:<35} n={n:<6} r=  N/A      p=  N/A")
        return
    f = flag(r, p)
    marker = f"  ◀ {f}" if f else ""
    print(f"{' '*indent}{label:<35} n={n:<6} r={r:>8.4f}  p={p:.4f}{marker}")

# ─────────────────────────────────────────────
# 2. SENTIMENT vs US MARKET
# ─────────────────────────────────────────────
SENTIMENT_VARS = ["sent_mean", "sent_neg_ratio", "sent_std",
                  "sent_shock_intensity", "fomc_doc_hawkish", "sent_shock_dummy"]

US_TARGETS = {
    "sp500_ret_t0":  wdf["sp500_ret"],
    "sp500_ret_t-1": wdf["sp500_ret"].shift(1),
    "sp500_ret_t-2": wdf["sp500_ret"].shift(2),
    "sp500_ret_t+1": wdf["sp500_ret"].shift(-1),
    "vix_change":    wdf["vix_change"],
    "sp500_vol_30d": wdf["sp500_vol_30d"],
}

print("=" * 80)
print("TASK 2 — SENTIMENT vs US MARKET CORRELATIONS")
print("=" * 80)

task2_rows = []

for sv in SENTIMENT_VARS:
    if sv not in wdf.columns:
        print(f"\n  [{sv}] NOT FOUND — skipping")
        continue
    print(f"\n  {sv}")
    print(f"  {'─'*70}")
    row = {"sentiment_var": sv}

    for tname, tseries in US_TARGETS.items():
        r, p, n = pearson_pair(wdf[sv], tseries)
        print_corr_row(f"Pearson vs {tname}", r, p, n)
        row[f"US_pearson_{tname}_r"] = r
        row[f"US_pearson_{tname}_p"] = p
        row[f"US_pearson_{tname}_n"] = n
        row[f"US_pearson_{tname}_flag"] = flag(r, p)

    # Spearman robustness
    r_sp, p_sp, n_sp = spearman_pair(wdf[sv], wdf["sp500_ret"])
    print_corr_row("Spearman vs sp500_ret", r_sp, p_sp, n_sp)
    row["US_spearman_sp500_r"] = r_sp
    row["US_spearman_sp500_p"] = p_sp
    row["US_spearman_sp500_n"] = n_sp
    row["US_spearman_sp500_flag"] = flag(r_sp, p_sp)

    task2_rows.append(row)

task2_df = pd.DataFrame(task2_rows)

# ─────────────────────────────────────────────
# 3. SENTIMENT vs COLOMBIA MARKET
# ─────────────────────────────────────────────
CO_TARGETS = {
    "colcap_ret_t0":  wdf["colcap_ret"],
    "colcap_ret_t-1": wdf["colcap_ret"].shift(1),
    "colcap_ret_t-2": wdf["colcap_ret"].shift(2),
    "colcap_ret_t+1": wdf["colcap_ret"].shift(-1),
    "usdcop_ret_t0":  wdf["usdcop_ret"],
    "usdcop_ret_t-1": wdf["usdcop_ret"].shift(1),
    "colcap_vol_30d": wdf["colcap_vol_30d"],
}

print("\n\n" + "=" * 80)
print("TASK 3 — SENTIMENT vs COLOMBIA MARKET CORRELATIONS")
print("=" * 80)

task3_rows = []

for sv in SENTIMENT_VARS:
    if sv not in wdf.columns:
        continue
    print(f"\n  {sv}")
    print(f"  {'─'*70}")
    row = {"sentiment_var": sv}

    for tname, tseries in CO_TARGETS.items():
        r, p, n = pearson_pair(wdf[sv], tseries)
        print_corr_row(f"Pearson vs {tname}", r, p, n)
        row[f"CO_pearson_{tname}_r"] = r
        row[f"CO_pearson_{tname}_p"] = p
        row[f"CO_pearson_{tname}_n"] = n
        row[f"CO_pearson_{tname}_flag"] = flag(r, p)

    task3_rows.append(row)

task3_df = pd.DataFrame(task3_rows)

# ─────────────────────────────────────────────
# 4. US-COLOMBIA CROSS CORRELATION MATRIX
# ─────────────────────────────────────────────
US_VARS  = ["sp500_ret", "vix_change", "dxy_ret", "brent_ret",
            "us10y_yield_diff", "fedfunds_diff"]
CO_VARS  = ["colcap_ret", "usdcop_ret", "co_10y_yield_diff",
            "co_on_interbank_diff"]

print("\n\n" + "=" * 80)
print("TASK 4 — US → COLOMBIA CROSS CORRELATION MATRIX")
print("=" * 80)

# Pad headers
col_w = 22
header_parts = [f"{'US Variable':<24}"] + [f"{v:>{col_w}}" for v in CO_VARS]
print("\n  " + "  ".join(header_parts))
print("  " + "─" * (24 + (col_w + 2) * len(CO_VARS)))

cross_rows = []
for uv in US_VARS:
    if uv not in wdf.columns:
        print(f"  {uv:<24}  [NOT FOUND]")
        continue
    parts = [f"{uv:<24}"]
    row = {"us_var": uv}
    for cv in CO_VARS:
        if cv not in wdf.columns:
            parts.append(f"{'N/A':>{col_w}}")
            continue
        r, p, n = pearson_pair(wdf[uv], wdf[cv])
        f = flag(r, p)
        marker = "*" if f == "STRONG" else ("·" if f == "RELEVANT" else " ")
        cell = f"{r:>7.4f}{marker}(p={p:.3f})" if not pd.isna(r) else "N/A"
        parts.append(f"{cell:>{col_w}}")
        row[f"{cv}_r"] = r
        row[f"{cv}_p"] = p
        row[f"{cv}_n"] = n
        row[f"{cv}_flag"] = f
    print("  " + "  ".join(parts))
    cross_rows.append(row)

print(f"\n  Legend: * = STRONG (|r|≥0.08, p<0.05)  · = RELEVANT (|r|≥0.05, p<0.10)")
cross_df = pd.DataFrame(cross_rows)

# ─────────────────────────────────────────────
# 5. ROLLING CORRELATIONS
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 5 — ROLLING CORRELATION: sent_mean vs sp500_ret (63-day window)")
print("=" * 80)

WINDOW = 63

roll_df = wdf[["date", "sent_mean", "sp500_ret"]].dropna().copy()
roll_df = roll_df.set_index("date")

# Compute rolling Pearson using corr()
rolling_r = roll_df["sent_mean"].rolling(WINDOW).corr(roll_df["sp500_ret"])
rolling_r = rolling_r.dropna()

mean_r = rolling_r.mean()
min_r  = rolling_r.min()
max_r  = rolling_r.max()
min_dt = rolling_r.idxmin()
max_dt = rolling_r.idxmax()

print(f"\n  Window: {WINDOW} trading days (≈ 1 quarter)")
print(f"  Total rolling observations: {len(rolling_r)}")
print(f"\n  Mean rolling r  : {mean_r:.4f}")
print(f"  Min rolling r   : {min_r:.4f}  on {min_dt.date()}")
print(f"  Max rolling r   : {max_r:.4f}  on {max_dt.date()}")

# Special windows
windows = {
    "COVID shock (Mar 2020)":       ("2020-03-01", "2020-03-31"),
    "Rate hike cycle (Mar-Dec 2022)": ("2022-03-01", "2022-12-31"),
    "Tariff shock (Apr 2025)":      ("2025-04-01", "2025-04-30"),
}

print("\n  Special period rolling correlations (mean within window):")
roll_window_stats = {}
for label, (start, end) in windows.items():
    sub = rolling_r[start:end]
    if len(sub) == 0:
        print(f"    {label:<42} No data")
        roll_window_stats[label] = np.nan
    else:
        mean_sub = sub.mean()
        print(f"    {label:<42} mean r = {mean_sub:.4f}  (n={len(sub)} days)")
        roll_window_stats[label] = mean_sub

# ─────────────────────────────────────────────
# 6. VARIABLE SELECTION RECOMMENDATION
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 6 — VARIABLE SELECTION RECOMMENDATION")
print("=" * 80)

def any_strong(sv, df2, col_pattern):
    """Return True if any flag column matching pattern contains STRONG."""
    flag_cols = [c for c in df2.columns if col_pattern in c and "_flag" in c]
    if df2.empty or sv not in df2["sentiment_var"].values:
        return False
    row = df2[df2["sentiment_var"] == sv].iloc[0]
    return any(row.get(c) == "STRONG" for c in flag_cols)

def any_relevant(sv, df2, col_pattern):
    flag_cols = [c for c in df2.columns if col_pattern in c and "_flag" in c]
    if df2.empty or sv not in df2["sentiment_var"].values:
        return False
    row = df2[df2["sentiment_var"] == sv].iloc[0]
    return any(row.get(c) in ("STRONG", "RELEVANT") for c in flag_cols)

def get_r(sv, df2, col):
    """Get a specific r value."""
    if df2.empty or sv not in df2["sentiment_var"].values:
        return np.nan
    row = df2[df2["sentiment_var"] == sv].iloc[0]
    return row.get(col, np.nan)

ranked = []
for sv in SENTIMENT_VARS:
    strong_us = any_strong(sv, task2_df, "US_pearson")
    strong_co = any_strong(sv, task3_df, "CO_pearson")
    relev_us  = any_relevant(sv, task2_df, "US_pearson")
    relev_co  = any_relevant(sv, task3_df, "CO_pearson")

    r_sp  = get_r(sv, task2_df, "US_pearson_sp500_ret_t0_r")
    r_lag1 = get_r(sv, task2_df, "US_pearson_sp500_ret_t-1_r")
    r_lag2 = get_r(sv, task2_df, "US_pearson_sp500_ret_t-2_r")
    r_co   = get_r(sv, task3_df, "CO_pearson_colcap_ret_t0_r")

    # Score: weighted sum of |r| across key targets
    r_vals = [v for v in [r_sp, r_lag1, r_lag2, r_co] if not pd.isna(v)]
    score = round(np.mean([abs(v) for v in r_vals]), 4) if r_vals else 0.0

    if strong_us or strong_co:
        rec = "INCLUDE"
    elif relev_us or relev_co:
        rec = "WEAK"
    else:
        rec = "EXCLUDE"

    ranked.append({
        "variable": sv,
        "r_sp500_contemp": r_sp,
        "r_sp500_lag1": r_lag1,
        "r_sp500_lag2": r_lag2,
        "r_colcap_contemp": r_co,
        "mean_abs_r": score,
        "strong_flag": "YES" if (strong_us or strong_co) else "",
        "recommendation": rec,
    })

ranked_df = pd.DataFrame(ranked).sort_values("mean_abs_r", ascending=False).reset_index(drop=True)

# Print ranked table
hdr = (f"  {'Variable':<24} {'r_SP500':>8} {'r_lag1':>8} {'r_lag2':>8} "
       f"{'r_ColCAP':>9} {'Score':>7} {'Strong':>6} {'Rec'}")
sep = "  " + "─" * 85
print(f"\n{sep}")
print(hdr)
print(sep)
for _, row in ranked_df.iterrows():
    def fmt(v): return f"{v:>8.4f}" if not pd.isna(v) else f"{'N/A':>8}"
    print(f"  {row['variable']:<24} {fmt(row['r_sp500_contemp'])} "
          f"{fmt(row['r_sp500_lag1'])} {fmt(row['r_sp500_lag2'])} "
          f"{fmt(row['r_colcap_contemp'])} {row['mean_abs_r']:>7.4f} "
          f"{row['strong_flag']:>6}  {row['recommendation']}")
print(sep)

# Final lists
include = ranked_df[ranked_df["recommendation"] == "INCLUDE"]["variable"].tolist()
weak    = ranked_df[ranked_df["recommendation"] == "WEAK"]["variable"].tolist()
exclude = ranked_df[ranked_df["recommendation"] == "EXCLUDE"]["variable"].tolist()

print(f"\n  ✅ INCLUDE ({len(include)}): {', '.join(include) if include else 'none'}")
print(f"  ⚠  WEAK    ({len(weak)}):    {', '.join(weak) if weak else 'none'}")
print(f"  ✗  EXCLUDE ({len(exclude)}): {', '.join(exclude) if exclude else 'none'}")

# ─────────────────────────────────────────────
# 7. BUILD FULL CORRELATION MATRIX CSV
# ─────────────────────────────────────────────
# Pairwise r and p for all working variables
ALL_VARS = [c for c in wdf.columns if c != "date"]
corr_records = []
for i, v1 in enumerate(ALL_VARS):
    for j, v2 in enumerate(ALL_VARS):
        if j <= i:
            continue
        r, p, n = pearson_pair(wdf[v1], wdf[v2])
        corr_records.append({"var1": v1, "var2": v2, "pearson_r": r,
                              "p_value": p, "n_obs": n,
                              "flag": flag(r, p)})
corr_df = pd.DataFrame(corr_records).sort_values("p_value")

# ─────────────────────────────────────────────
# 8. SAVE FILES
# ─────────────────────────────────────────────
out = "Data Clean & Preprocessing"

corr_df.to_csv(f"{out}/correlation_matrix.csv", index=False)
ranked_df.to_csv(f"{out}/variable_selection.csv", index=False)

# Formatted report
lines = []
lines += ["=" * 80,
          "STEP 3.2 — CORRELATION ANALYSIS & VARIABLE RELEVANCE SCREENING",
          "Thesis: US Financial Narrative Transmission to Colombian Markets",
          f"Date range: {df['date'].min().date()} → {df['date'].max().date()}",
          f"Significance thresholds: RELEVANT |r|≥{R_RELEV}, p<{ALPHA_RELEV}"
          f"  |  STRONG |r|≥{R_STRONG}, p<{ALPHA_STRONG}",
          "=" * 80, ""]

lines += ["DIFFERENCED VARIABLES (I(1) → I(0)):",
          "  " + ", ".join([f"{v}_diff" for v in DIFF_VARS]),
          "All other variables used as-is.", ""]

lines += ["─" * 80, "TASK 2 — SENTIMENT vs US MARKET", "─" * 80]
for sv in SENTIMENT_VARS:
    lines.append(f"\n  {sv}")
    if task2_df.empty or sv not in task2_df["sentiment_var"].values:
        lines.append("    Not found"); continue
    row = task2_df[task2_df["sentiment_var"] == sv].iloc[0]
    for tname in US_TARGETS.keys():
        r = row.get(f"US_pearson_{tname}_r", np.nan)
        p = row.get(f"US_pearson_{tname}_p", np.nan)
        n = row.get(f"US_pearson_{tname}_n", 0)
        f2 = row.get(f"US_pearson_{tname}_flag", "")
        marker = f"  ◀ {f2}" if f2 else ""
        lines.append(f"    Pearson vs {tname:<25} r={r:>8}, p={p}, n={n}{marker}")
    r = row.get("US_spearman_sp500_r", np.nan)
    p = row.get("US_spearman_sp500_p", np.nan)
    n = row.get("US_spearman_sp500_n", 0)
    f2 = row.get("US_spearman_sp500_flag", "")
    marker = f"  ◀ {f2}" if f2 else ""
    lines.append(f"    Spearman vs sp500_ret              r={r:>8}, p={p}, n={n}{marker}")

lines += ["", "─" * 80, "TASK 3 — SENTIMENT vs COLOMBIA MARKET", "─" * 80]
for sv in SENTIMENT_VARS:
    lines.append(f"\n  {sv}")
    if task3_df.empty or sv not in task3_df["sentiment_var"].values:
        lines.append("    Not found"); continue
    row = task3_df[task3_df["sentiment_var"] == sv].iloc[0]
    for tname in CO_TARGETS.keys():
        r = row.get(f"CO_pearson_{tname}_r", np.nan)
        p = row.get(f"CO_pearson_{tname}_p", np.nan)
        n = row.get(f"CO_pearson_{tname}_n", 0)
        f2 = row.get(f"CO_pearson_{tname}_flag", "")
        marker = f"  ◀ {f2}" if f2 else ""
        lines.append(f"    Pearson vs {tname:<25} r={r:>8}, p={p}, n={n}{marker}")

lines += ["", "─" * 80, "TASK 4 — US–COLOMBIA CROSS CORRELATIONS", "─" * 80, ""]
for row in cross_rows:
    uv = row["us_var"]
    lines.append(f"  {uv}:")
    for cv in CO_VARS:
        r = row.get(f"{cv}_r", np.nan)
        p = row.get(f"{cv}_p", np.nan)
        f2 = row.get(f"{cv}_flag", "")
        marker = f"  ◀ {f2}" if f2 else ""
        lines.append(f"    vs {cv:<30} r={r}, p={p}{marker}")

lines += ["", "─" * 80, "TASK 5 — ROLLING CORRELATION (sent_mean vs sp500_ret, 63-day)", "─" * 80,
          f"  Mean: {mean_r:.4f}",
          f"  Min:  {min_r:.4f}  on {min_dt.date()}",
          f"  Max:  {max_r:.4f}  on {max_dt.date()}", ""]
for label, val in roll_window_stats.items():
    lines.append(f"  {label:<42} mean r = {val:.4f}" if not pd.isna(val) else f"  {label}: no data")

lines += ["", "─" * 80, "TASK 6 — VARIABLE SELECTION", "─" * 80, ""]
lines.append(f"  {'Variable':<24} {'r_SP500':>8} {'r_lag1':>8} {'r_lag2':>8} {'r_ColCAP':>9} {'Score':>7} {'Rec'}")
lines.append("  " + "─" * 70)
for _, row in ranked_df.iterrows():
    def fmt(v): return f"{v:>8.4f}" if not pd.isna(v) else f"{'N/A':>8}"
    lines.append(f"  {row['variable']:<24} {fmt(row['r_sp500_contemp'])} "
                 f"{fmt(row['r_sp500_lag1'])} {fmt(row['r_sp500_lag2'])} "
                 f"{fmt(row['r_colcap_contemp'])} {row['mean_abs_r']:>7.4f}  {row['recommendation']}")
lines += ["",
          f"INCLUDE ({len(include)}): {', '.join(include) if include else 'none'}",
          f"WEAK    ({len(weak)}): {', '.join(weak) if weak else 'none'}",
          f"EXCLUDE ({len(exclude)}): {', '.join(exclude) if exclude else 'none'}",
          "", "─" * 80,
          "FILES SAVED:",
          "  correlation_matrix.csv",
          "  variable_selection.csv",
          "  step_3_2_correlation_report.txt",
          ""]

with open(f"{out}/step_3_2_correlation_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\n\n{'='*80}")
print("FILES SAVED")
print(f"{'='*80}")
print(f"  {out}/correlation_matrix.csv  ({len(corr_df)} pairs)")
print(f"  {out}/variable_selection.csv")
print(f"  {out}/step_3_2_correlation_report.txt")
print("\nStep 3.2 complete.")
