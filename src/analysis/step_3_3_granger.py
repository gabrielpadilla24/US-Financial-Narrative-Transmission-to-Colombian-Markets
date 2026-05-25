"""
Step 3.3 — Granger Causality Tests
Thesis: US Financial Narrative Transmission to Colombian Markets

NOTE: Task 4 prompt was truncated. Scope inferred as:
  sp500_ret → colcap_ret, sp500_ret → usdcop_ret,
  vix_change → colcap_ret, vix_change → usdcop_ret,
  dxy_ret → colcap_ret, dxy_ret → usdcop_ret,
  brent_ret → colcap_ret, fedfunds_diff → co_on_interbank_diff
  (lags 1, 2, 3, 5)
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. LOAD & BUILD STATIONARY WORKING FRAME
# ─────────────────────────────────────────────
df = pd.read_csv("Data Clean & Preprocessing/master_sentiment_daily.csv",
                 parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}\n")

DIFF_VARS = ["us10y_yield", "us2y_yield", "yield_spread_10y2y",
             "fedfunds", "co_10y_yield", "co_on_interbank"]

wdf = df[["date"]].copy()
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
for v in DIFF_VARS:
    if v in df.columns:
        wdf[f"{v}_diff"] = df[v].diff()

LAGS = [1, 2, 3, 5]
ALPHA = 0.05

# ─────────────────────────────────────────────
# HELPER: run Granger test on clean pair
# ─────────────────────────────────────────────
def granger_pair(cause_series, effect_series, lags, cause_name, effect_name):
    """
    Run grangercausalitytests for the given lags.
    Returns a list of result dicts and a summary dict.
    """
    combined = pd.concat([effect_series, cause_series], axis=1).dropna()
    n_obs = len(combined)

    if n_obs < max(lags) + 20:
        return None, {"cause": cause_name, "effect": effect_name,
                      "n_obs": n_obs, "conclusion": "Insufficient data",
                      "best_lag": None, "best_p": None}

    try:
        results = grangercausalitytests(combined, maxlag=max(lags), verbose=False)
    except Exception as e:
        return None, {"cause": cause_name, "effect": effect_name,
                      "n_obs": n_obs, "conclusion": f"Error: {e}",
                      "best_lag": None, "best_p": None}

    lag_rows = []
    best_p = 1.0
    best_lag = None

    for lag in lags:
        if lag not in results:
            continue
        tests = results[lag][0]
        f_stat  = round(tests["ssr_ftest"][0], 4)
        f_pval  = round(tests["ssr_ftest"][1], 4)
        chi_stat = round(tests["ssr_chi2test"][0], 4)
        chi_pval = round(tests["ssr_chi2test"][1], 4)

        if f_pval < best_p:
            best_p = f_pval
            best_lag = lag

        lag_rows.append({
            "cause": cause_name, "effect": effect_name,
            "lag": lag, "n_obs": n_obs,
            "f_stat": f_stat, "f_pval": f_pval,
            "chi_stat": chi_stat, "chi_pval": chi_pval,
        })

    conclusion = "GRANGER-CAUSES" if best_p < ALPHA else "no granger causality"
    summary = {"cause": cause_name, "effect": effect_name,
               "n_obs": n_obs, "conclusion": conclusion,
               "best_lag": best_lag, "best_p": round(best_p, 4)}

    return lag_rows, summary

def print_granger_block(cause, effect, lag_rows, summary):
    marker = "✓" if summary["conclusion"] == "GRANGER-CAUSES" else "✗"
    print(f"\n  {marker}  {cause} → {effect}  "
          f"(n={summary['n_obs']}  best_p={summary['best_p']}  "
          f"best_lag={summary['best_lag']})")
    if lag_rows:
        print(f"    {'Lag':>4}  {'F-stat':>10}  {'F p-val':>8}  "
              f"{'Chi2':>10}  {'Chi2 p':>8}")
        print(f"    {'─'*4}  {'─'*10}  {'─'*8}  {'─'*10}  {'─'*8}")
        for r in lag_rows:
            sig = " *" if r["f_pval"] < ALPHA else ("  ·" if r["f_pval"] < 0.10 else "")
            print(f"    {r['lag']:>4}  {r['f_stat']:>10.4f}  "
                  f"{r['f_pval']:>8.4f}  {r['chi_stat']:>10.4f}  "
                  f"{r['chi_pval']:>8.4f}{sig}")
    print(f"    ⟹  {summary['conclusion']}")

# Accumulate all results
all_lag_rows  = []
all_summaries = []

def run_and_collect(cause_col, effect_col):
    if cause_col not in wdf.columns:
        print(f"\n  [SKIP] {cause_col} not found")
        return
    if effect_col not in wdf.columns:
        print(f"\n  [SKIP] {effect_col} not found")
        return
    rows, summ = granger_pair(wdf[cause_col], wdf[effect_col],
                               LAGS, cause_col, effect_col)
    print_granger_block(cause_col, effect_col, rows, summ)
    if rows:
        all_lag_rows.extend(rows)
    all_summaries.append(summ)

# ─────────────────────────────────────────────
# TASK 1 — SENTIMENT → SP500_RET
# ─────────────────────────────────────────────
print("=" * 80)
print("TASK 1 — SENTIMENT → SP500_RET (primary hypothesis)")
print("=" * 80)

SENTIMENT_VARS = ["sent_mean", "sent_neg_ratio", "sent_shock_intensity",
                  "sent_std", "fomc_doc_hawkish"]

for sv in SENTIMENT_VARS:
    run_and_collect(sv, "sp500_ret")

# ─────────────────────────────────────────────
# TASK 2 — SENTIMENT → SP500_VOL_30D
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 2 — SENTIMENT → SP500_VOL_30D (volatility channel)")
print("=" * 80)

for sv in ["sent_mean", "sent_neg_ratio", "sent_shock_intensity"]:
    run_and_collect(sv, "sp500_vol_30d")

# ─────────────────────────────────────────────
# TASK 3 — SENTIMENT → COLCAP_RET + FINANCIAL BASELINES
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 3 — SENTIMENT → COLCAP_RET (transmission hypothesis)")
print("=" * 80)

for sv in ["sent_mean", "sent_neg_ratio", "sent_shock_intensity"]:
    run_and_collect(sv, "colcap_ret")

print("\n  ── Financial transmission baselines ──")
for cause in ["sp500_ret", "vix_change", "brent_ret", "fedfunds_diff"]:
    run_and_collect(cause, "colcap_ret")

# ─────────────────────────────────────────────
# TASK 4 — US MARKET → COLOMBIA (control tests)
# NOTE: original prompt was truncated; scope inferred
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 4 — US MARKET → COLOMBIA (control tests)")
print("  [NOTE: Task 4 prompt was truncated — scope inferred from thesis context]")
print("=" * 80)

# sp500_ret → colcap/usdcop
run_and_collect("sp500_ret", "colcap_ret")
run_and_collect("sp500_ret", "usdcop_ret")

# vix → colcap/usdcop
run_and_collect("vix_change", "colcap_ret")
run_and_collect("vix_change", "usdcop_ret")

# dxy → colcap/usdcop
run_and_collect("dxy_ret", "colcap_ret")
run_and_collect("dxy_ret", "usdcop_ret")

# brent → colcap
run_and_collect("brent_ret", "colcap_ret")

# rates → Colombian rates
run_and_collect("fedfunds_diff", "co_on_interbank_diff")
run_and_collect("us10y_yield_diff", "co_10y_yield_diff")

# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("SUMMARY — ALL GRANGER CAUSALITY TESTS")
print("=" * 80)

summ_df = pd.DataFrame(all_summaries)

# Print header
hdr = (f"  {'Cause':<28} {'Effect':<24} {'n':>5}  "
       f"{'Best p':>8}  {'Opt lag':>7}  {'Conclusion'}")
sep = "  " + "─" * 90
print(f"\n{sep}")
print(hdr)
print(sep)

granger_yes = []
granger_no  = []
insuff      = []

for _, r in summ_df.iterrows():
    bp   = f"{r['best_p']:.4f}" if r["best_p"] is not None else "—"
    bl   = str(r["best_lag"]) if r["best_lag"] is not None else "—"
    conc = r["conclusion"]
    mark = "✓" if conc == "GRANGER-CAUSES" else ("!" if "Error" in str(conc)
                                                   or "Insuff" in str(conc) else "✗")
    print(f"  {mark} {r['cause']:<27} {r['effect']:<24} {r['n_obs']:>5}  "
          f"{bp:>8}  {bl:>7}  {conc}")
    if conc == "GRANGER-CAUSES":
        granger_yes.append(f"{r['cause']} → {r['effect']} (lag {r['best_lag']}, p={r['best_p']})")
    elif conc == "no granger causality":
        granger_no.append(f"{r['cause']} → {r['effect']}")
    else:
        insuff.append(f"{r['cause']} → {r['effect']}: {conc}")

print(sep)

print(f"\n✓  GRANGER CAUSES ({len(granger_yes)}):")
for s in granger_yes:
    print(f"    {s}")

print(f"\n✗  NO GRANGER CAUSALITY ({len(granger_no)}):")
for s in granger_no:
    print(f"    {s}")

if insuff:
    print(f"\n⚠  ERRORS / INSUFFICIENT DATA ({len(insuff)}):")
    for s in insuff:
        print(f"    {s}")

# ─────────────────────────────────────────────
# SAVE OUTPUTS
# ─────────────────────────────────────────────
out = "Data Clean & Preprocessing"

lag_df = pd.DataFrame(all_lag_rows)
lag_df.to_csv(f"{out}/granger_lag_results.csv", index=False)
summ_df.to_csv(f"{out}/granger_summary.csv", index=False)

# Formatted text report
report = []
report += [
    "=" * 80,
    "STEP 3.3 — GRANGER CAUSALITY TESTS",
    "Thesis: US Financial Narrative Transmission to Colombian Markets",
    f"Date range: {df['date'].min().date()} → {df['date'].max().date()}",
    "Significance level: α = 0.05",
    "Test: ssr_ftest (F-statistic) and ssr_chi2test from statsmodels",
    "Lags tested: 1, 2, 3, 5",
    "Differenced variables: us10y_yield_diff, us2y_yield_diff,",
    "  yield_spread_10y2y_diff, fedfunds_diff, co_10y_yield_diff,",
    "  co_on_interbank_diff",
    "NOTE: Task 4 prompt was truncated — scope inferred from thesis context.",
    "=" * 80, "",
]

section_map = {
    "TASK 1 — SENTIMENT → SP500_RET": [
        (sv, "sp500_ret") for sv in SENTIMENT_VARS],
    "TASK 2 — SENTIMENT → SP500_VOL_30D": [
        (sv, "sp500_vol_30d") for sv in
        ["sent_mean", "sent_neg_ratio", "sent_shock_intensity"]],
    "TASK 3 — SENTIMENT → COLCAP_RET + BASELINES": (
        [(sv, "colcap_ret") for sv in
         ["sent_mean", "sent_neg_ratio", "sent_shock_intensity"]] +
        [(c, "colcap_ret") for c in
         ["sp500_ret", "vix_change", "brent_ret", "fedfunds_diff"]]),
    "TASK 4 — US MARKET → COLOMBIA (inferred scope)": [
        ("sp500_ret", "colcap_ret"), ("sp500_ret", "usdcop_ret"),
        ("vix_change", "colcap_ret"), ("vix_change", "usdcop_ret"),
        ("dxy_ret", "colcap_ret"), ("dxy_ret", "usdcop_ret"),
        ("brent_ret", "colcap_ret"),
        ("fedfunds_diff", "co_on_interbank_diff"),
        ("us10y_yield_diff", "co_10y_yield_diff"),
    ],
}

for section, pairs in section_map.items():
    report += [f"{'─'*70}", section, f"{'─'*70}"]
    for cause, effect in pairs:
        mask = (summ_df["cause"] == cause) & (summ_df["effect"] == effect)
        if mask.sum() == 0:
            report.append(f"\n  {cause} → {effect}: not tested")
            continue
        s = summ_df[mask].iloc[0]
        marker = "✓" if s["conclusion"] == "GRANGER-CAUSES" else "✗"
        report.append(f"\n  {marker} {cause} → {effect}  "
                      f"(n={s['n_obs']}, best_p={s['best_p']}, "
                      f"opt_lag={s['best_lag']})")
        report.append(f"    Conclusion: {s['conclusion']}")
        subset = lag_df[(lag_df["cause"] == cause) & (lag_df["effect"] == effect)]
        if not subset.empty:
            report.append(f"    {'Lag':>4}  {'F-stat':>10}  {'F p-val':>8}  "
                          f"{'Chi2':>10}  {'Chi2 p':>8}")
            for _, row in subset.iterrows():
                sig = " *" if row["f_pval"] < ALPHA else ""
                report.append(f"    {int(row['lag']):>4}  {row['f_stat']:>10.4f}  "
                               f"{row['f_pval']:>8.4f}  {row['chi_stat']:>10.4f}  "
                               f"{row['chi_pval']:>8.4f}{sig}")
    report.append("")

report += ["=" * 80, "FINAL SUMMARY", "=" * 80, ""]
report += [f"✓ GRANGER CAUSES ({len(granger_yes)}):"]
report += [f"    {s}" for s in granger_yes]
report += ["", f"✗ NO GRANGER CAUSALITY ({len(granger_no)}):"]
report += [f"    {s}" for s in granger_no]
if insuff:
    report += ["", f"⚠ ERRORS/INSUFFICIENT ({len(insuff)}):"]
    report += [f"    {s}" for s in insuff]
report += ["", "─" * 80,
           "FILES SAVED:",
           "  granger_lag_results.csv  — per-lag F/Chi2 stats",
           "  granger_summary.csv      — one row per (cause, effect) pair",
           "  step_3_3_granger_report.txt",
           ""]

with open(f"{out}/step_3_3_granger_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print(f"\n\n{'='*80}")
print("FILES SAVED")
print(f"{'='*80}")
print(f"  {out}/granger_lag_results.csv   ({len(lag_df)} rows)")
print(f"  {out}/granger_summary.csv       ({len(summ_df)} pairs)")
print(f"  {out}/step_3_3_granger_report.txt")
print("\nStep 3.3 complete.")
