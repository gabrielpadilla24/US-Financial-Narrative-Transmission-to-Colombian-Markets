"""
Step 3.1 — Stationarity Tests (ADF / KPSS)
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv("Data Clean & Preprocessing/master_sentiment_daily.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

print(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}\n")

# ─────────────────────────────────────────────
# 1. VARIABLE GROUPS
# ─────────────────────────────────────────────
groups = {
    "A — US Market Returns":     ["sp500_ret", "dxy_ret", "brent_ret",
                                   "vix_change", "us10y_change", "us2y_change"],
    "B — US Market Levels":      ["vix_close", "us10y_yield", "us2y_yield",
                                   "yield_spread_10y2y", "fedfunds", "sp500_vol_30d"],
    "C — Colombia Returns":      ["colcap_ret", "usdcop_ret", "co_10y_change",
                                   "co_on_interbank_change"],
    "D — Colombia Levels":       ["colcap_vol_30d", "usdcop_vol_30d",
                                   "co_10y_yield", "co_on_interbank"],
    "E — Sentiment Indicators":  ["sent_mean", "sent_neg_ratio", "sent_std",
                                   "sent_shock_intensity", "fomc_doc_hawkish",
                                   "fomc_doc_sent_mean", "fomc_stmt_sent"],
}

FOMC_SPECIAL = {"fomc_doc_sent_mean", "fomc_stmt_sent"}
MIN_OBS = 50
ALPHA = 0.05

# ─────────────────────────────────────────────
# 2. TEST FUNCTIONS
# ─────────────────────────────────────────────
def run_adf(series):
    """Run ADF test. Returns dict with results."""
    s = series.dropna()
    if len(s) < MIN_OBS:
        return None
    result = adfuller(s, maxlag=20, regression="c", autolag="AIC")
    stat, pval, lags, nobs, crit = result[0], result[1], result[2], result[3], result[4]
    stationary = pval < ALPHA
    return {
        "adf_stat": round(stat, 4),
        "adf_pval": round(pval, 4),
        "adf_lags": lags,
        "adf_nobs": nobs,
        "adf_cv1": round(crit["1%"], 3),
        "adf_cv5": round(crit["5%"], 3),
        "adf_cv10": round(crit["10%"], 3),
        "adf_stationary": stationary,
    }

def run_kpss(series):
    """Run KPSS test. Returns dict with results."""
    s = series.dropna()
    if len(s) < MIN_OBS:
        return None
    stat, pval, lags, crit = kpss(s, regression="c", nlags="auto")
    # KPSS: H0 = stationary → reject (non-stationary) when p < alpha
    stationary = pval > ALPHA
    return {
        "kpss_stat": round(stat, 4),
        "kpss_pval": round(pval, 4),
        "kpss_lags": lags,
        "kpss_cv1": round(crit["1%"], 3),
        "kpss_cv5": round(crit["5%"], 3),
        "kpss_cv10": round(crit["10%"], 3),
        "kpss_stationary": stationary,
    }

def combined_conclusion(adf_stat, kpss_stat):
    """Map ADF + KPSS stationarity flags to conclusion string."""
    if adf_stat and kpss_stat:
        return "I(0) confirmed"
    elif adf_stat and not kpss_stat:
        return "Weak evidence I(0)"
    elif not adf_stat and kpss_stat:
        return "Conflicting — check"
    else:
        return "I(1) — needs differencing"

def action_from_conclusion(conclusion):
    if conclusion == "I(0) confirmed":
        return "Use as-is"
    elif conclusion == "Weak evidence I(0)":
        return "Use as-is (monitor)"
    elif conclusion == "Conflicting — check":
        return "Flag for review"
    else:
        return "Use _diff version"

# ─────────────────────────────────────────────
# 3. RUN TESTS ON ALL VARIABLES
# ─────────────────────────────────────────────
results = []
diff_series = {}   # supplementary dataframe of differenced series

group_label_map = {}
for grp, vars_ in groups.items():
    for v in vars_:
        group_label_map[v] = grp.split(" — ")[0]  # e.g. "A"

def test_variable(var, series, group, label_suffix=""):
    row = {"variable": var + label_suffix, "group": group}

    s = series.dropna()
    n = len(s)
    row["n_obs"] = n

    if n < MIN_OBS:
        row["adf_stat"] = row["adf_pval"] = row["adf_lags"] = "—"
        row["adf_cv1"] = row["adf_cv5"] = row["adf_cv10"] = "—"
        row["kpss_stat"] = row["kpss_pval"] = row["kpss_lags"] = "—"
        row["kpss_cv1"] = row["kpss_cv5"] = row["kpss_cv10"] = "—"
        row["conclusion"] = "Insufficient data"
        row["action"] = "Skip"
        return row

    adf = run_adf(series)
    kpss_r = run_kpss(series)

    row.update(adf)
    row.update(kpss_r)
    row["conclusion"] = combined_conclusion(adf["adf_stationary"], kpss_r["kpss_stationary"])
    row["action"] = action_from_conclusion(row["conclusion"])
    return row


print("=" * 80)
print("RUNNING STATIONARITY TESTS")
print("=" * 80)

for grp_name, variables in groups.items():
    grp_code = grp_name.split(" — ")[0]
    print(f"\n{'─'*70}")
    print(f"Group {grp_name}")
    print(f"{'─'*70}")

    for var in variables:
        if var not in df.columns:
            print(f"  [{var}] ⚠  NOT FOUND in dataframe — skipping")
            continue

        series = df[var]
        n_valid = series.dropna().shape[0]

        # FOMC special treatment
        is_fomc = var in FOMC_SPECIAL
        tag = " [FOMC — sparse]" if is_fomc else ""

        if n_valid < MIN_OBS:
            print(f"  [{var}] ✗ Only {n_valid} obs after dropna — insufficient data")
            results.append({
                "variable": var, "group": grp_code, "n_obs": n_valid,
                "adf_stat": "—", "adf_pval": "—", "adf_lags": "—",
                "adf_cv1": "—", "adf_cv5": "—", "adf_cv10": "—",
                "kpss_stat": "—", "kpss_pval": "—", "kpss_lags": "—",
                "kpss_cv1": "—", "kpss_cv5": "—", "kpss_cv10": "—",
                "conclusion": "Insufficient data", "action": "Skip"
            })
            continue

        row = test_variable(var, series, grp_code)
        results.append(row)

        adf_flag = "✓ STAT" if row["adf_stationary"] else "✗ NON-STAT"
        kpss_flag = "✓ STAT" if row["kpss_stationary"] else "✗ NON-STAT"

        print(f"\n  {var}{tag}  (n={row['n_obs']})")
        print(f"    ADF  → stat={row['adf_stat']:>9}, p={row['adf_pval']:.4f}, "
              f"lags={row['adf_lags']}  {adf_flag}")
        print(f"          crit: 1%={row['adf_cv1']}, 5%={row['adf_cv5']}, "
              f"10%={row['adf_cv10']}")
        print(f"    KPSS → stat={row['kpss_stat']:>9}, p={row['kpss_pval']:.4f}, "
              f"lags={row['kpss_lags']}  {kpss_flag}")
        print(f"          crit: 1%={row['kpss_cv1']}, 5%={row['kpss_cv5']}, "
              f"10%={row['kpss_cv10']}")
        print(f"    ⟹  {row['conclusion']}  →  {row['action']}")

# ─────────────────────────────────────────────
# 4. HANDLE NON-STATIONARY → FIRST DIFFERENCES
# ─────────────────────────────────────────────
needs_diff = [r for r in results if r["conclusion"] in
              ("I(1) — needs differencing", "Conflicting — check")]

print("\n\n" + "=" * 80)
print("TASK 3 — FIRST-DIFFERENCE TESTS FOR NON-STATIONARY / CONFLICTING")
print("=" * 80)

diff_results = []

for r in needs_diff:
    var = r["variable"]
    grp = r["group"]

    if var not in df.columns:
        continue

    diff_col = var + "_diff"
    d_series = df[var].diff()
    diff_series[diff_col] = d_series

    n_valid = d_series.dropna().shape[0]
    print(f"\n  {var} → testing {diff_col}  (n={n_valid})")

    if n_valid < MIN_OBS:
        print(f"    ✗ Insufficient obs after differencing ({n_valid})")
        diff_results.append({
            "variable": diff_col, "group": grp, "n_obs": n_valid,
            "adf_stat": "—", "adf_pval": "—", "adf_lags": "—",
            "adf_cv1": "—", "adf_cv5": "—", "adf_cv10": "—",
            "kpss_stat": "—", "kpss_pval": "—", "kpss_lags": "—",
            "kpss_cv1": "—", "kpss_cv5": "—", "kpss_cv10": "—",
            "conclusion": "Insufficient data (diff)", "action": "Skip",
            "parent_var": var
        })
        continue

    adf = run_adf(d_series)
    kpss_r = run_kpss(d_series)
    conc = combined_conclusion(adf["adf_stationary"], kpss_r["kpss_stationary"])

    adf_flag = "✓ STAT" if adf["adf_stationary"] else "✗ NON-STAT"
    kpss_flag = "✓ STAT" if kpss_r["kpss_stationary"] else "✗ NON-STAT"

    achieved = "✓ Differencing achieves stationarity" if conc in \
               ("I(0) confirmed", "Weak evidence I(0)") else \
               "✗ Still non-stationary after differencing"

    print(f"    ADF  → stat={adf['adf_stat']:>9}, p={adf['adf_pval']:.4f}  {adf_flag}")
    print(f"    KPSS → stat={kpss_r['kpss_stat']:>9}, p={kpss_r['kpss_pval']:.4f}  {kpss_flag}")
    print(f"    ⟹  {conc}  |  {achieved}")

    dr = {"variable": diff_col, "group": grp, "n_obs": n_valid,
          "conclusion": conc + " (diff)", "action": "Use _diff version",
          "parent_var": var}
    dr.update(adf)
    dr.update(kpss_r)
    diff_results.append(dr)

# ─────────────────────────────────────────────
# 5. FOMC SPARSE SERIES — extra note
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 4 — FOMC SPARSE VARIABLE NOTES")
print("=" * 80)

for fv in FOMC_SPECIAL:
    if fv in df.columns:
        total = len(df[fv])
        valid = df[fv].dropna().shape[0]
        pct_nan = 100 * (1 - valid / total)
        print(f"\n  {fv}:")
        print(f"    Total rows      : {total}")
        print(f"    Non-NaN rows    : {valid}  ({100-pct_nan:.1f}% populated)")
        print(f"    NaN rows        : {total - valid}  ({pct_nan:.1f}% missing)")
        print(f"    Test basis      : dropna() applied — effective n = {valid}")
        # find its result
        for r in results:
            if r["variable"] == fv:
                print(f"    Test conclusion : {r['conclusion']}")

# ─────────────────────────────────────────────
# 6. SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("TASK 5 — SUMMARY TABLE")
print("=" * 80)

res_df = pd.DataFrame(results)
res_df = res_df.sort_values(["group", "conclusion"]).reset_index(drop=True)

# Print-friendly table
header = f"{'Variable':<28} {'Grp':>3} {'ADF stat':>10} {'ADF p':>7} " \
         f"{'KPSS stat':>10} {'KPSS p':>7} {'Conclusion':<28} {'Action'}"
sep = "─" * 115
print(sep)
print(header)
print(sep)

for _, row in res_df.iterrows():
    adf_s  = f"{row['adf_stat']}"  if row['adf_stat']  != "—" else "—"
    adf_p  = f"{float(row['adf_pval']):.4f}" if row['adf_pval']  != "—" else "—"
    kpss_s = f"{row['kpss_stat']}" if row['kpss_stat'] != "—" else "—"
    kpss_p = f"{float(row['kpss_pval']):.4f}" if row['kpss_pval'] != "—" else "—"
    print(f"{row['variable']:<28} {row['group']:>3} {adf_s:>10} {adf_p:>7} "
          f"{kpss_s:>10} {kpss_p:>7} {row['conclusion']:<28} {row['action']}")

print(sep)

# ─── Sub-lists ───────────────────────────────
confirmed_i0  = res_df[res_df["conclusion"].isin(["I(0) confirmed", "Weak evidence I(0)"])]["variable"].tolist()
needs_diff_list = res_df[res_df["conclusion"] == "I(1) — needs differencing"]["variable"].tolist()
conflicting   = res_df[res_df["conclusion"] == "Conflicting — check"]["variable"].tolist()
insuff        = res_df[res_df["conclusion"] == "Insufficient data"]["variable"].tolist()

print("\n✅ CONFIRMED I(0) — ready for models as-is:")
for v in confirmed_i0:
    print(f"   {v}")

print("\n⚠  NEEDS DIFFERENCING — use _diff version:")
for v in needs_diff_list:
    print(f"   {v}")

print("\n🔍 CONFLICTING RESULTS — flag for manual review:")
for v in conflicting:
    print(f"   {v}")

if insuff:
    print("\n⛔ INSUFFICIENT DATA — skipped:")
    for v in insuff:
        print(f"   {v}")

# ─────────────────────────────────────────────
# 7. SAVE OUTPUTS
# ─────────────────────────────────────────────
out_dir = "Data Clean & Preprocessing"

# 7a. stationarity_results.csv
csv_cols = ["variable", "group", "n_obs",
            "adf_stat", "adf_pval", "adf_lags", "adf_cv1", "adf_cv5", "adf_cv10",
            "kpss_stat", "kpss_pval", "kpss_lags", "kpss_cv1", "kpss_cv5", "kpss_cv10",
            "conclusion", "action"]
res_df[csv_cols].to_csv(f"{out_dir}/stationarity_results.csv", index=False)

# Also save diff results
if diff_results:
    diff_df = pd.DataFrame(diff_results)
    diff_df.to_csv(f"{out_dir}/stationarity_diff_results.csv", index=False)

# 7b. Formatted text report
import io, sys

report_lines = []

report_lines.append("=" * 80)
report_lines.append("STEP 3.1 — STATIONARITY TESTS (ADF / KPSS)")
report_lines.append("Thesis: US Financial Narrative Transmission to Colombian Markets")
report_lines.append(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
report_lines.append(f"Observations: {df.shape[0]}")
report_lines.append("Significance level: α = 0.05")
report_lines.append("=" * 80)
report_lines.append("")
report_lines.append("METHODOLOGY")
report_lines.append("─" * 40)
report_lines.append("ADF test: H₀ = unit root (non-stationary). Reject H₀ (stationary) if p < 0.05.")
report_lines.append("          automatic lag selection via AIC (maxlags=20), regression='c'")
report_lines.append("KPSS test: H₀ = stationary. Reject H₀ (non-stationary) if p < 0.05.")
report_lines.append("          nlags='auto', regression='c'")
report_lines.append("")
report_lines.append("COMBINED CONCLUSION LOGIC")
report_lines.append("─" * 40)
report_lines.append("ADF stat + KPSS stat  → I(0) confirmed")
report_lines.append("ADF stat + KPSS n-s   → Weak evidence I(0)")
report_lines.append("ADF n-s  + KPSS stat  → Conflicting — check")
report_lines.append("ADF n-s  + KPSS n-s   → I(1) — needs differencing")
report_lines.append("")

for grp_name, variables in groups.items():
    grp_code = grp_name.split(" — ")[0]
    report_lines.append("─" * 70)
    report_lines.append(f"Group {grp_name}")
    report_lines.append("─" * 70)
    for var in variables:
        rows = res_df[res_df["variable"] == var]
        if rows.empty:
            report_lines.append(f"  {var}: NOT FOUND")
            continue
        r = rows.iloc[0]
        report_lines.append(f"\n  {var}  (n={r['n_obs']})")
        if r["adf_stat"] != "—":
            report_lines.append(f"    ADF : stat={r['adf_stat']}, p={float(r['adf_pval']):.4f}, "
                                 f"lags={r['adf_lags']}")
            report_lines.append(f"          crit 1%={r['adf_cv1']}, 5%={r['adf_cv5']}, 10%={r['adf_cv10']}")
            report_lines.append(f"    KPSS: stat={r['kpss_stat']}, p={float(r['kpss_pval']):.4f}, "
                                 f"lags={r['kpss_lags']}")
            report_lines.append(f"          crit 1%={r['kpss_cv1']}, 5%={r['kpss_cv5']}, 10%={r['kpss_cv10']}")
        report_lines.append(f"    ⟹  {r['conclusion']}  →  {r['action']}")
    report_lines.append("")

report_lines.append("=" * 80)
report_lines.append("FIRST-DIFFERENCE RESULTS (for I(1) / Conflicting variables)")
report_lines.append("=" * 80)
if diff_results:
    diff_df2 = pd.DataFrame(diff_results)
    for _, dr in diff_df2.iterrows():
        report_lines.append(f"\n  {dr['variable']}  (parent: {dr.get('parent_var','?')}, n={dr['n_obs']})")
        if dr["adf_stat"] != "—":
            report_lines.append(f"    ADF : stat={dr['adf_stat']}, p={float(dr['adf_pval']):.4f}")
            report_lines.append(f"    KPSS: stat={dr['kpss_stat']}, p={float(dr['kpss_pval']):.4f}")
        report_lines.append(f"    ⟹  {dr['conclusion']}")
else:
    report_lines.append("  (no variables required differencing)")

report_lines.append("")
report_lines.append("=" * 80)
report_lines.append("FINAL CLASSIFICATION")
report_lines.append("=" * 80)
report_lines.append(f"\n✅ I(0) confirmed / Weak evidence — use as-is ({len(confirmed_i0)} variables):")
for v in confirmed_i0:
    report_lines.append(f"   {v}")
report_lines.append(f"\n⚠  I(1) — needs differencing ({len(needs_diff_list)} variables):")
for v in needs_diff_list:
    report_lines.append(f"   {v}")
report_lines.append(f"\n🔍 Conflicting ({len(conflicting)} variables):")
for v in conflicting:
    report_lines.append(f"   {v}")
if insuff:
    report_lines.append(f"\n⛔ Insufficient data — skipped ({len(insuff)} variables):")
    for v in insuff:
        report_lines.append(f"   {v}")

report_lines.append("")
report_lines.append("=" * 80)
report_lines.append("FOMC SPARSE VARIABLE NOTES")
report_lines.append("=" * 80)
for fv in FOMC_SPECIAL:
    if fv in df.columns:
        total = len(df[fv])
        valid = df[fv].dropna().shape[0]
        pct_nan = 100 * (1 - valid / total)
        report_lines.append(f"\n  {fv}:")
        report_lines.append(f"    Total rows: {total} | Non-NaN: {valid} ({100-pct_nan:.1f}% populated) | NaN: {total-valid} ({pct_nan:.1f}%)")
        for r in results:
            if r["variable"] == fv:
                report_lines.append(f"    Test conclusion: {r['conclusion']} | Effective n = {r['n_obs']}")

report_lines.append("")
report_lines.append("Files saved:")
report_lines.append("  stationarity_results.csv")
report_lines.append("  stationarity_diff_results.csv  (if applicable)")
report_lines.append("  step_3_1_stationarity_report.txt")
report_lines.append("")

with open(f"{out_dir}/step_3_1_stationarity_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\n\n{'='*80}")
print("FILES SAVED")
print(f"{'='*80}")
print(f"  {out_dir}/stationarity_results.csv")
if diff_results:
    print(f"  {out_dir}/stationarity_diff_results.csv")
print(f"  {out_dir}/step_3_1_stationarity_report.txt")
print("\nStep 3.1 complete.")
