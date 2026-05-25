"""
Step 3.4 — Multicollinearity Analysis (VIF)
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from scipy import stats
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
    "fomc_release_day",
]
for v in AS_IS:
    if v in df.columns:
        wdf[v] = df[v]
for v in DIFF_VARS:
    if v in df.columns:
        wdf[f"{v}_diff"] = df[v].diff()

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def vif_flag(v):
    if v < 5:   return "LOW"
    if v < 10:  return "MODERATE"
    return "HIGH"

def action_vif(v):
    if v < 5:   return "Keep"
    if v < 10:  return "Monitor"
    return "Consider dropping"

def compute_vif(varlist, label=""):
    """Drop NaN complete cases, compute VIF for each variable."""
    sub = wdf[varlist].dropna()
    n   = len(sub)
    X   = add_constant(sub)
    rows = []
    for i, var in enumerate(varlist):
        col_idx = list(X.columns).index(var)
        v = variance_inflation_factor(X.values, col_idx)
        rows.append({"variable": var, "vif": round(v, 3),
                     "flag": vif_flag(v), "action": action_vif(v)})
    vif_df = pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
    return vif_df, n

def print_vif_table(vif_df, n_obs, title=""):
    if title:
        print(f"\n  {title}  (n={n_obs} complete cases)")
    sep = "  " + "─" * 58
    print(sep)
    print(f"  {'Variable':<28} {'VIF':>7}  {'Flag':<10}  Action")
    print(sep)
    for _, r in vif_df.iterrows():
        mark = "▲" if r["flag"] == "HIGH" else ("△" if r["flag"] == "MODERATE" else " ")
        print(f"  {mark} {r['variable']:<27} {r['vif']:>7.3f}  {r['flag']:<10}  {r['action']}")
    print(sep)
    high = vif_df[vif_df["flag"] == "HIGH"]["variable"].tolist()
    mod  = vif_df[vif_df["flag"] == "MODERATE"]["variable"].tolist()
    if high: print(f"  ▲ HIGH VIF: {', '.join(high)}")
    if mod:  print(f"  △ MODERATE VIF: {', '.join(mod)}")

# ─────────────────────────────────────────────
# 1. CANDIDATE VARIABLE SETS
# ─────────────────────────────────────────────
US_CONTROLS    = ["sp500_ret", "sp500_vol_30d", "vix_change", "vix_close",
                  "dxy_ret", "brent_ret", "us10y_yield_diff", "fedfunds_diff"]
COLOMBIA_VARS  = ["colcap_ret", "usdcop_ret", "colcap_vol_30d",
                  "co_10y_yield_diff", "co_on_interbank_diff"]
SENT_INCLUDE   = ["sent_mean", "sent_neg_ratio", "sent_shock_intensity"]
SENT_WEAK      = ["sent_std", "fomc_doc_hawkish", "sent_shock_dummy"]
FOMC_FLAGS     = ["fomc_release_day", "fomc_doc_hawkish"]

ALL_CANDIDATES = (US_CONTROLS + COLOMBIA_VARS + SENT_INCLUDE + SENT_WEAK +
                  ["fomc_release_day"])
# Deduplicate preserving order
seen = set()
ALL_CANDS_DEDUP = []
for v in ALL_CANDIDATES:
    if v not in seen and v in wdf.columns:
        seen.add(v)
        ALL_CANDS_DEDUP.append(v)

# ─────────────────────────────────────────────
# 2. FULL CANDIDATE VIF
# ─────────────────────────────────────────────
print("=" * 70)
print("TASK 2 — VIF: FULL CANDIDATE SET")
print("=" * 70)

vif_full, n_full = compute_vif(ALL_CANDS_DEDUP)
print_vif_table(vif_full, n_full, "Full candidate set")

# ─────────────────────────────────────────────
# 3. SENTIMENT-ONLY VIF
# ─────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("TASK 3 — VIF: SENTIMENT VARIABLES ONLY")
print("=" * 70)

sent_all = [v for v in SENT_INCLUDE + SENT_WEAK if v in wdf.columns]
vif_sent, n_sent = compute_vif(sent_all)
print_vif_table(vif_sent, n_sent, "Sentiment-only")

# ─────────────────────────────────────────────
# 4. US FINANCIAL CONTROLS VIF
# ─────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("TASK 4 — VIF: US FINANCIAL CONTROLS ONLY")
print("=" * 70)

us_avail = [v for v in US_CONTROLS if v in wdf.columns]
vif_us, n_us = compute_vif(us_avail)
print_vif_table(vif_us, n_us, "US financial controls")

# Explicit vix_close vs vix_change check
for pair in [("vix_close", "vix_change")]:
    if all(v in wdf.columns for v in pair):
        sub = wdf[list(pair)].dropna()
        r, p = stats.pearsonr(sub[pair[0]], sub[pair[1]])
        print(f"\n  Correlation {pair[0]} vs {pair[1]}: r={r:.4f}, p={p:.4f}")
        if abs(r) > 0.70:
            print(f"  ⚠  |r|={abs(r):.3f} > 0.70 — HIGH collinearity: "
                  f"prefer {pair[1]} (stationary, better for models)")

# ─────────────────────────────────────────────
# 5. CORRELATION HEATMAP DATA
# ─────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("TASK 5 — CORRELATION MATRIX (all candidates)")
print("=" * 70)

sub = wdf[ALL_CANDS_DEDUP].dropna()
corr_mat = sub.corr(method="pearson")

# Print upper triangle with flagging
print(f"\n  Complete cases: {len(sub)}")
print(f"\n  Pairs with |r| > 0.70 (potentially problematic):")
print(f"  {'─'*60}")
problem_pairs = []
for i in range(len(ALL_CANDS_DEDUP)):
    for j in range(i + 1, len(ALL_CANDS_DEDUP)):
        v1, v2 = ALL_CANDS_DEDUP[i], ALL_CANDS_DEDUP[j]
        r = corr_mat.loc[v1, v2]
        if abs(r) > 0.70:
            problem_pairs.append((v1, v2, round(r, 4)))
            print(f"  ▲ {v1:<28} × {v2:<28}  r = {r:>7.4f}")

if not problem_pairs:
    print("  None found — no pair exceeds |r| = 0.70")

# Print full matrix in blocks for readability
print(f"\n  Full Pearson correlation matrix ({len(ALL_CANDS_DEDUP)} vars):")
vars_short = ALL_CANDS_DEDUP

# Print in 8-column chunks
chunk = 8
for start in range(0, len(vars_short), chunk):
    cols = vars_short[start:start + chunk]
    header = f"  {'':28}" + "".join(f"{c[:7]:>9}" for c in cols)
    print(f"\n{header}")
    print("  " + "─" * (28 + 9 * len(cols)))
    for row_var in vars_short:
        row_str = f"  {row_var:<28}"
        for col_var in cols:
            r = corr_mat.loc[row_var, col_var]
            if row_var == col_var:
                row_str += f"{'1.000':>9}"
            else:
                marker = "▲" if abs(r) > 0.70 else (" " if abs(r) < 0.50 else "·")
                row_str += f"{r:>8.3f}{marker}"
        print(row_str)

# ─────────────────────────────────────────────
# 6. FINAL VARIABLE RECOMMENDATIONS
# ─────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("TASK 6 — FINAL VARIABLE RECOMMENDATIONS BY MODEL")
print("=" * 70)

# Determine which vars have HIGH VIF in full set
high_vif_full = set(vif_full[vif_full["flag"] == "HIGH"]["variable"].tolist())
# Also track sentiment redundancy from Task 3
high_vif_sent = set(vif_sent[vif_sent["flag"] == "HIGH"]["variable"].tolist())

def check_vif_set(varlist):
    """Return VIF table for a given subset."""
    avail = [v for v in varlist if v in wdf.columns]
    if len(avail) < 2:
        return pd.DataFrame(), 0
    return compute_vif(avail)

# MODEL A — OLS: sp500_ret as dependent
model_a_candidates = (
    [v for v in US_CONTROLS if v != "sp500_ret" and v not in high_vif_full] +
    [v for v in SENT_INCLUDE if v not in high_vif_full and v not in high_vif_sent]
)
# Always prefer vix_change over vix_close; drop vix_close if both present
if "vix_close" in model_a_candidates and "vix_change" in model_a_candidates:
    model_a_candidates.remove("vix_close")

vif_a, n_a = check_vif_set(model_a_candidates)

print(f"\n  MODEL A — OLS (dependent: sp500_ret)")
print(f"  {'─'*60}")
print(f"  Independent variables ({len(model_a_candidates)}):")
for v in model_a_candidates:
    vrow = vif_a[vif_a["variable"] == v] if not vif_a.empty else pd.DataFrame()
    vv = f"{vrow.iloc[0]['vif']:.2f}" if not vrow.empty else "N/A"
    print(f"    {v:<30}  VIF = {vv}")
print(f"  Complete cases: {n_a}")
max_vif_a = vif_a["vif"].max() if not vif_a.empty else float("nan")
print(f"  Max VIF in set: {max_vif_a:.3f}  "
      f"{'✓ No VIF > 10' if max_vif_a < 10 else '⚠ VIF > 10 present'}")

# MODEL B — VAR system
# Include stationary macro + sentiment drivers; exclude redundant levels
var_system_vars = [
    "sp500_ret", "vix_change", "dxy_ret", "brent_ret",
    "fedfunds_diff", "us10y_yield_diff",
    "colcap_ret", "usdcop_ret", "co_10y_yield_diff",
    "sent_mean", "sent_neg_ratio",
]
var_system_vars = [v for v in var_system_vars if v in wdf.columns]
vif_b, n_b = check_vif_set(var_system_vars)

print(f"\n  MODEL B — VAR System")
print(f"  {'─'*60}")
print(f"  Endogenous variables ({len(var_system_vars)}):")
for v in var_system_vars:
    vrow = vif_b[vif_b["variable"] == v] if not vif_b.empty else pd.DataFrame()
    vv = f"{vrow.iloc[0]['vif']:.2f}" if not vrow.empty else "N/A"
    print(f"    {v:<30}  VIF = {vv}")
print(f"  Complete cases: {n_b}")
max_vif_b = vif_b["vif"].max() if not vif_b.empty else float("nan")
print(f"  Max VIF in set: {max_vif_b:.3f}  "
      f"{'✓ No VIF > 10' if max_vif_b < 10 else '⚠ VIF > 10 present'}")
print(f"\n  Suggested Cholesky ordering (most exogenous → most endogenous):")
cholesky = [
    "fedfunds_diff      (monetary policy — most exogenous, set by FOMC)",
    "us10y_yield_diff   (US rates — driven by fed + market)",
    "vix_change         (US risk sentiment)",
    "sp500_ret          (US equity — aggregates above signals)",
    "dxy_ret            (dollar — reacts to US conditions)",
    "brent_ret          (oil — global commodity, semi-exogenous to Colombia)",
    "sent_mean          (narrative sentiment — contemporaneous to markets)",
    "sent_neg_ratio     (negative tone — sentiment complement)",
    "colcap_ret         (Colombia equity — downstream of all above)",
    "usdcop_ret         (COP — most endogenous, absorbs all shocks)",
    "co_10y_yield_diff  (Colombia rates — most endogenous fixed income)",
]
for line in cholesky:
    print(f"    {line}")

# MODEL C — GARCH: sp500_vol_30d
model_c_candidates = [
    "sp500_ret", "vix_change", "us10y_yield_diff",
    "fedfunds_diff", "dxy_ret", "sent_mean", "sent_neg_ratio",
]
model_c_candidates = [v for v in model_c_candidates if v in wdf.columns]
vif_c, n_c = check_vif_set(model_c_candidates)

print(f"\n  MODEL C — GARCH (variance equation for sp500_vol_30d)")
print(f"  {'─'*60}")
print(f"  Regressors ({len(model_c_candidates)}):")
for v in model_c_candidates:
    vrow = vif_c[vif_c["variable"] == v] if not vif_c.empty else pd.DataFrame()
    vv = f"{vrow.iloc[0]['vif']:.2f}" if not vrow.empty else "N/A"
    print(f"    {v:<30}  VIF = {vv}")
print(f"  Complete cases: {n_c}")
max_vif_c = vif_c["vif"].max() if not vif_c.empty else float("nan")
print(f"  Max VIF in set: {max_vif_c:.3f}  "
      f"{'✓ No VIF > 10' if max_vif_c < 10 else '⚠ VIF > 10 present'}")

# MODEL D — Colombia transmission: colcap_ret
model_d_candidates = [
    "sp500_ret", "vix_change", "brent_ret", "dxy_ret",
    "fedfunds_diff", "us10y_yield_diff",
    "usdcop_ret", "co_10y_yield_diff",
    "sent_mean", "sent_neg_ratio",
]
model_d_candidates = [v for v in model_d_candidates if v in wdf.columns]
vif_d, n_d = check_vif_set(model_d_candidates)

print(f"\n  MODEL D — Colombia Transmission (dependent: colcap_ret)")
print(f"  {'─'*60}")
print(f"  Independent variables ({len(model_d_candidates)}):")
for v in model_d_candidates:
    vrow = vif_d[vif_d["variable"] == v] if not vif_d.empty else pd.DataFrame()
    vv = f"{vrow.iloc[0]['vif']:.2f}" if not vrow.empty else "N/A"
    print(f"    {v:<30}  VIF = {vv}")
print(f"  Complete cases: {n_d}")
max_vif_d = vif_d["vif"].max() if not vif_d.empty else float("nan")
print(f"  Max VIF in set: {max_vif_d:.3f}  "
      f"{'✓ No VIF > 10' if max_vif_d < 10 else '⚠ VIF > 10 present'}")

# ─────────────────────────────────────────────
# 7. SAVE OUTPUTS
# ─────────────────────────────────────────────
out = "Data Clean & Preprocessing"

# vif_analysis.csv — all tasks
vif_full["scope"]   = "full"
vif_sent["scope"]   = "sentiment_only"
vif_us["scope"]     = "us_controls"
vif_combined = pd.concat([vif_full, vif_sent, vif_us], ignore_index=True)
vif_combined.to_csv(f"{out}/vif_analysis.csv", index=False)

# final_variable_sets.csv
model_rows = []
for model, varlist, vif_df2 in [
    ("A_OLS_sp500ret",     model_a_candidates, vif_a),
    ("B_VAR_system",       var_system_vars,    vif_b),
    ("C_GARCH_vol",        model_c_candidates, vif_c),
    ("D_Colombia_colcap",  model_d_candidates, vif_d),
]:
    for v in varlist:
        vrow = vif_df2[vif_df2["variable"] == v] if not vif_df2.empty else pd.DataFrame()
        vv = round(vrow.iloc[0]["vif"], 3) if not vrow.empty else None
        model_rows.append({"model": model, "variable": v, "vif": vv})
var_sets_df = pd.DataFrame(model_rows)
var_sets_df.to_csv(f"{out}/final_variable_sets.csv", index=False)

# Correlation matrix CSV
corr_mat.to_csv(f"{out}/correlation_matrix_candidates.csv")

# Text report
lines = []
lines += ["=" * 70,
          "STEP 3.4 — MULTICOLLINEARITY ANALYSIS (VIF)",
          "Thesis: US Financial Narrative Transmission to Colombian Markets",
          f"Date: {pd.Timestamp.today().date()}",
          "Threshold: LOW < 5 | MODERATE 5–10 | HIGH > 10",
          "=" * 70, ""]

for title, vdf, n, scope in [
    ("TASK 2 — FULL CANDIDATE SET", vif_full[vif_full["scope"]=="full"], n_full, "full"),
    ("TASK 3 — SENTIMENT ONLY",     vif_sent[vif_sent["scope"]=="sentiment_only"], n_sent, "sent"),
    ("TASK 4 — US FINANCIAL CONTROLS", vif_us[vif_us["scope"]=="us_controls"], n_us, "us"),
]:
    lines += [f"{'─'*60}", title, f"{'─'*60}",
              f"  Complete cases: {n}",
              f"  {'Variable':<28} {'VIF':>7}  Flag"]
    for _, r in vdf.iterrows():
        lines.append(f"  {r['variable']:<28} {r['vif']:>7.3f}  {r['flag']}")
    lines.append("")

lines += ["─" * 60, "TASK 5 — PROBLEMATIC CORRELATION PAIRS (|r| > 0.70)", "─" * 60]
if problem_pairs:
    for v1, v2, r in problem_pairs:
        lines.append(f"  {v1} × {v2}  →  r = {r}")
else:
    lines.append("  None found.")
lines.append("")

lines += ["─" * 60, "TASK 6 — FINAL VARIABLE SETS BY MODEL", "─" * 60, ""]

lines += ["  MODEL A — OLS (dep: sp500_ret)",
          f"  Variables: {', '.join(model_a_candidates)}",
          f"  Max VIF: {max_vif_a:.3f}", ""]
lines += ["  MODEL B — VAR System",
          f"  Variables: {', '.join(var_system_vars)}",
          f"  Max VIF: {max_vif_b:.3f}",
          "  Cholesky order: " + " → ".join(
              [s.split()[0] for s in cholesky]), ""]
lines += ["  MODEL C — GARCH (dep: sp500_vol_30d)",
          f"  Variables: {', '.join(model_c_candidates)}",
          f"  Max VIF: {max_vif_c:.3f}", ""]
lines += ["  MODEL D — Colombia Transmission (dep: colcap_ret)",
          f"  Variables: {', '.join(model_d_candidates)}",
          f"  Max VIF: {max_vif_d:.3f}", ""]

lines += ["─" * 60,
          "FILES SAVED:",
          "  vif_analysis.csv",
          "  final_variable_sets.csv",
          "  correlation_matrix_candidates.csv",
          "  step_3_4_vif_report.txt", ""]

with open(f"{out}/step_3_4_vif_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\n\n{'='*70}")
print("FILES SAVED")
print(f"{'='*70}")
print(f"  {out}/vif_analysis.csv            ({len(vif_combined)} rows across 3 scopes)")
print(f"  {out}/final_variable_sets.csv     (variable sets for 4 models)")
print(f"  {out}/correlation_matrix_candidates.csv")
print(f"  {out}/step_3_4_vif_report.txt")
print("\nStep 3.4 complete.")
