"""
Step 3.5 — Final Dataset Construction
Thesis: US Financial Narrative Transmission to Colombian Markets

Builds master_dataset_final.csv — the single input for Phase 4.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

OUT = "Data Clean & Preprocessing"

# ─────────────────────────────────────────────
# 0. LOAD SOURCE DATA & PRIOR RESULTS
# ─────────────────────────────────────────────
df = pd.read_csv(f"{OUT}/master_sentiment_daily.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

stat_df  = pd.read_csv(f"{OUT}/stationarity_results.csv")
vif_df   = pd.read_csv(f"{OUT}/vif_analysis.csv")
gran_df  = pd.read_csv(f"{OUT}/granger_summary.csv")

print("=" * 72)
print("STEP 3.5 — FINAL DATASET CONSTRUCTION")
print("=" * 72)
print(f"Source rows: {df.shape[0]}  |  Source cols: {df.shape[1]}")
print(f"Date range : {df['date'].min().date()} → {df['date'].max().date()}\n")

# ─────────────────────────────────────────────
# TASK 1 — STATIONARITY TRANSFORMATIONS
# ─────────────────────────────────────────────
print("─" * 72)
print("TASK 1 — STATIONARITY TRANSFORMATIONS")
print("─" * 72)

DIFF_MAP = {
    "us10y_yield_diff":     "us10y_yield",
    "us2y_yield_diff":      "us2y_yield",
    "yield_spread_diff":    "yield_spread_10y2y",
    "fedfunds_diff":        "fedfunds",
    "co_10y_yield_diff":    "co_10y_yield",
    "co_on_interbank_diff": "co_on_interbank",
}

for new_col, src_col in DIFF_MAP.items():
    df[new_col] = df[src_col].diff()
    n_valid = df[new_col].notna().sum()
    print(f"  {new_col:<26}  ← {src_col}.diff()   "
          f"(non-NaN: {n_valid})")

# ─────────────────────────────────────────────
# TASK 2 — DROP REDUNDANT / REPLACED COLUMNS
# ─────────────────────────────────────────────
print(f"\n{'─'*72}")
print("TASK 2 — DROP REDUNDANT / REPLACED VARIABLES")
print("─" * 72)

# Columns to retain as _level reference (not for modelling)
LEVEL_RENAME = {
    "us10y_yield":       "us10y_yield_level",
    "us2y_yield":        "us2y_yield_level",
    "yield_spread_10y2y":"yield_spread_level",
    "fedfunds":          "fedfunds_level",
    "co_10y_yield":      "co_10y_yield_level",
    "co_on_interbank":   "co_on_interbank_level",
}
for old, new in LEVEL_RENAME.items():
    if old in df.columns:
        df = df.rename(columns={old: new})

# Columns to drop entirely
DROP_COLS = [
    "sent_shock_intensity",   # identical to sent_neg_ratio (demeaned) — r=1.0
    "vix_close",              # collinear with sp500_vol_30d (r=0.781)
    "fomc_release_day",       # collinear with fomc_doc_hawkish (r=0.836)
    # Intermediate / price levels not used in models
    "sp500_close",
    "dxy_close",
    "tw_dollar_close",
    "tw_dollar_ret",          # redundant with dxy_ret
    "brent_close",
    "colcap_close",
    "usdcop_close",
]

actually_dropped = []
not_found = []
for col in DROP_COLS:
    if col in df.columns:
        df = df.drop(columns=[col])
        actually_dropped.append(col)
    else:
        not_found.append(col)

for col in actually_dropped:
    reason = {
        "sent_shock_intensity": "r=1.000 with sent_neg_ratio (linear transform)",
        "vix_close":            "r=0.781 with sp500_vol_30d, non-stationary",
        "fomc_release_day":     "r=0.836 with fomc_doc_hawkish",
        "sp500_close":          "price level — not stationary, not in models",
        "dxy_close":            "price level — not stationary, not in models",
        "tw_dollar_close":      "price level — not stationary, not in models",
        "tw_dollar_ret":        "redundant with dxy_ret",
        "brent_close":          "price level — not stationary, not in models",
        "colcap_close":         "price level — not stationary, not in models",
        "usdcop_close":         "price level — not stationary, not in models",
    }.get(col, "dropped")
    print(f"  DROPPED  {col:<30}  Reason: {reason}")

if not_found:
    print(f"\n  NOT FOUND (already absent): {', '.join(not_found)}")

# ─────────────────────────────────────────────
# TASK 3 — MODEL VARIABLE SETS
# ─────────────────────────────────────────────
print(f"\n{'─'*72}")
print("TASK 3 — MODEL VARIABLE SETS")
print("─" * 72)

MODEL_A_OLS = [
    "sp500_ret",          # dependent variable
    "sent_mean",          # primary sentiment
    "sent_neg_ratio",     # negativity intensity
    "vix_change",         # volatility signal
    "dxy_ret",            # dollar
    "brent_ret",          # oil / commodity
    "fedfunds_diff",      # monetary policy
    "fomc_doc_hawkish",   # FOMC tone
]

MODEL_B_VAR = [
    "sent_mean",          # most exogenous (narrative)
    "sent_neg_ratio",     # sentiment intensity
    "fomc_doc_hawkish",   # FOMC tone
    "vix_change",         # volatility
    "sp500_ret",          # US equity
    "dxy_ret",            # dollar
    "colcap_ret",         # Colombia equity (most endogenous)
]

MODEL_C_GARCH = [
    "sp500_vol_30d",      # dependent (conditional variance)
    "sent_mean",          # sentiment in variance equation
    "sent_neg_ratio",     # negativity in variance equation
    "vix_change",         # control
]

MODEL_D_COLOMBIA = [
    "colcap_ret",         # dependent
    "sp500_ret",          # US transmission
    "vix_change",         # risk channel
    "brent_ret",          # oil channel
    "sent_mean",          # sentiment transmission
    "sent_neg_ratio",     # negativity transmission
    "usdcop_ret",         # exchange rate
    "fomc_doc_hawkish",   # Fed communication
]

EVENT_STUDY_VARS = [
    "sp500_ret", "colcap_ret", "usdcop_ret",
    "vix_change", "sent_mean", "sent_neg_ratio",
    "sent_shock_dummy",   # threshold indicator for events
    "fomc_doc_hawkish",
]

ALL_MODEL_VARS = sorted(set(
    MODEL_A_OLS + MODEL_B_VAR + MODEL_C_GARCH +
    MODEL_D_COLOMBIA + EVENT_STUDY_VARS
))

models_map = {
    "MODEL_A_OLS":       MODEL_A_OLS,
    "MODEL_B_VAR":       MODEL_B_VAR,
    "MODEL_C_GARCH":     MODEL_C_GARCH,
    "MODEL_D_COLOMBIA":  MODEL_D_COLOMBIA,
    "EVENT_STUDY":       EVENT_STUDY_VARS,
}

for mname, mvars in models_map.items():
    missing = [v for v in mvars if v not in df.columns]
    status = "✓ all present" if not missing else f"⚠ MISSING: {missing}"
    print(f"  {mname:<20}  {len(mvars):>2} vars   {status}")

# ─────────────────────────────────────────────
# TASK 4 — QUALITY CHECK
# ─────────────────────────────────────────────
print(f"\n{'─'*72}")
print("TASK 4 — FINAL QUALITY CHECK")
print("─" * 72)

# 4a. Shape
print(f"\n  4a. Shape: {df.shape[0]} rows × {df.shape[1]} columns")

# 4b. NaN counts — all columns
nan_counts = df.isnull().sum()
nan_pct    = (nan_counts / len(df) * 100).round(2)
print(f"\n  4b. NaN counts (model variables only):")
print(f"      {'Variable':<28} {'NaN':>6}  {'%':>6}  Status")
print(f"      {'─'*28} {'─'*6}  {'─'*6}  {'─'*20}")
for v in ALL_MODEL_VARS:
    if v not in df.columns:
        print(f"      {'  '+v:<28} {'N/A':>6}  {'N/A':>6}  ⚠ NOT FOUND")
        continue
    n = nan_counts[v]
    p = nan_pct[v]
    # Expected NaN: diff vars lose 1 row; FOMC sparse vars expected high NaN
    fomc_sparse = v in ("fomc_doc_hawkish", "fomc_doc_sent_mean", "fomc_stmt_sent")
    if n == 0:
        status = "✓ complete"
    elif fomc_sparse:
        status = "✓ expected (FOMC only)"
    elif n <= 5:
        status = f"✓ diff lag ({n} rows)"
    else:
        status = f"⚠ CHECK ({n} NaN)"
    print(f"      {'  '+v:<28} {n:>6}  {p:>5.1f}%  {status}")

# 4c. Date range
print(f"\n  4c. Date range: {df['date'].min().date()} → {df['date'].max().date()}")
n_days  = (df['date'].max() - df['date'].min()).days
n_years = n_days / 365.25
print(f"      {len(df)} calendar observations over {n_years:.1f} years")

# 4d. Duplicate dates
dupes = df['date'].duplicated().sum()
print(f"\n  4d. Duplicate dates: {dupes}  {'✓ none' if dupes == 0 else '⚠ DUPLICATES FOUND'}")

# 4e. Descriptive stats for model variables
print(f"\n  4e. Descriptive statistics — all model variables:")
model_vars_present = [v for v in ALL_MODEL_VARS if v in df.columns]
desc = df[model_vars_present].describe().T
desc = desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]

hdr = (f"      {'Variable':<26} {'count':>6}  {'mean':>9}  {'std':>9}  "
       f"{'min':>9}  {'p25':>9}  {'p50':>9}  {'p75':>9}  {'max':>9}")
sep = "      " + "─" * 95
print(sep)
print(hdr)
print(sep)
for var, row in desc.iterrows():
    print(f"      {var:<26} {int(row['count']):>6}  {row['mean']:>9.4f}  "
          f"{row['std']:>9.4f}  {row['min']:>9.4f}  {row['25%']:>9.4f}  "
          f"{row['50%']:>9.4f}  {row['75%']:>9.4f}  {row['max']:>9.4f}")
print(sep)

# 4f. Model variable presence confirmation
print(f"\n  4f. Model variable presence check:")
all_ok = True
for mname, mvars in models_map.items():
    missing = [v for v in mvars if v not in df.columns]
    if missing:
        print(f"      ⚠ {mname}: MISSING {missing}")
        all_ok = False
    else:
        print(f"      ✓ {mname}: all {len(mvars)} variables present")
if all_ok:
    print(f"\n      ✓ ALL MODEL VARIABLES CONFIRMED PRESENT")

# ─────────────────────────────────────────────
# TASK 5 — VARIABLE JUSTIFICATION TABLE
# ─────────────────────────────────────────────
print(f"\n{'─'*72}")
print("TASK 5 — VARIABLE JUSTIFICATION TABLE")
print("─" * 72)

# Build lookup helpers
def get_stationarity(var):
    """Return stationarity conclusion for var or its _diff parent."""
    row = stat_df[stat_df["variable"] == var]
    if not row.empty:
        return row.iloc[0]["conclusion"]
    # Try stripping _diff
    base = var.replace("_diff", "")
    row = stat_df[stat_df["variable"] == base]
    if not row.empty:
        return row.iloc[0]["conclusion"] + " → diff"
    return "—"

def get_vif(var):
    """Max VIF across all scopes from full-set analysis."""
    sub = vif_df[(vif_df["variable"] == var) & (vif_df["scope"] == "full")]
    if not sub.empty:
        v = sub.iloc[0]["vif"]
        return f"{v:.2f}" if v != float("inf") else "∞"
    return "—"

def get_granger(var):
    """Whether var Granger-causes sp500_ret or colcap_ret."""
    results = []
    for effect in ["sp500_ret", "colcap_ret", "sp500_vol_30d"]:
        row = gran_df[(gran_df["cause"] == var) & (gran_df["effect"] == effect)]
        if not row.empty and row.iloc[0]["conclusion"] == "GRANGER-CAUSES":
            results.append(f"→{effect}(p={row.iloc[0]['best_p']})")
    return "; ".join(results) if results else "no"

def get_models(var):
    """Comma-separated list of models containing the variable."""
    m = []
    for mname, mvars in models_map.items():
        if var in mvars:
            m.append(mname.replace("MODEL_", "").replace("_", ""))
    return ", ".join(m) if m else "—"

# Variable metadata
VAR_META = {
    # US financial
    "sp500_ret":          ("US return",    "Yahoo Finance",    "A(dep),B,C,D,Event"),
    "sp500_vol_30d":      ("US vol",       "computed 30d std", "C(dep)"),
    "vix_change":         ("US risk",      "CBOE via Yahoo",   "A,B,C,D,Event"),
    "dxy_ret":            ("US dollar ret","St.Louis FRED",    "A,B,D"),
    "brent_ret":          ("Commodity ret","EIA via Yahoo",    "A,D"),
    "us10y_yield_diff":   ("US rate Δ",    "St.Louis FRED",    "—"),
    "us2y_yield_diff":    ("US rate Δ",    "St.Louis FRED",    "—"),
    "yield_spread_diff":  ("Spread Δ",     "computed",         "—"),
    "fedfunds_diff":      ("Fed rate Δ",   "St.Louis FRED",    "A"),
    # Sentiment
    "sent_mean":          ("Sentiment",    "Guardian NLP",     "A,B,C,D,Event"),
    "sent_neg_ratio":     ("Sentiment",    "Guardian NLP",     "A,B,C,D,Event"),
    "sent_std":           ("Sentiment",    "Guardian NLP",     "—"),
    "sent_shock_dummy":   ("Sentiment",    "Guardian NLP",     "Event"),
    "fomc_doc_hawkish":   ("FOMC tone",    "FOMC docs NLP",    "A,B,D,Event"),
    "fomc_doc_sent_mean": ("FOMC sent",    "FOMC docs NLP",    "—"),
    "fomc_stmt_sent":     ("FOMC stmt",    "FOMC docs NLP",    "—"),
    # Colombia
    "colcap_ret":         ("CO equity",    "Bolsa de Valores", "B,D(dep),Event"),
    "colcap_vol_30d":     ("CO vol",       "computed 30d std", "—"),
    "usdcop_ret":         ("COP return",   "BanRep/Yahoo",     "D,Event"),
    "usdcop_vol_30d":     ("COP vol",      "computed 30d std", "—"),
    "co_10y_yield_diff":  ("CO rate Δ",    "BanRep",           "—"),
    "co_on_interbank_diff":("CO O/N rate Δ","BanRep",          "—"),
    # Controls / flags
    "co_holiday_fill":    ("Flag",         "computed",         "—"),
    "fomc_flag":          ("Flag",         "FOMC calendar",    "—"),
    "fomc_is_statement":  ("Flag",         "FOMC calendar",    "—"),
    "fomc_rate_decision": ("Flag",         "FOMC calendar",    "—"),
    "news_gap":           ("Flag",         "computed",         "—"),
    "sent_pos_ratio":     ("Sentiment",    "Guardian NLP",     "—"),
    "n_articles":         ("Count",        "Guardian NLP",     "—"),
    "sent_pos_mean":      ("Sentiment",    "Guardian NLP",     "—"),
    "sent_neg_mean":      ("Sentiment",    "Guardian NLP",     "—"),
    "sent_neu_mean":      ("Sentiment",    "Guardian NLP",     "—"),
    "sent_net_median":    ("Sentiment",    "Guardian NLP",     "—"),
    "fomc_doc_sent_neg":  ("FOMC sent",    "FOMC docs NLP",    "—"),
    "fomc_n_paragraphs":  ("Count",        "FOMC docs NLP",    "—"),
    "fomc_min_sent":      ("FOMC sent",    "FOMC docs NLP",    "—"),
}

# Level columns (renamed)
LEVEL_COLS = [c for c in df.columns if c.endswith("_level")]
MODELLING_COLS = [c for c in df.columns if c != "date" and not c.endswith("_level")
                  and not c.endswith("_outlier")]
OUTLIER_COLS   = [c for c in df.columns if c.endswith("_outlier")]

justif_rows = []

print(f"\n  {'Variable':<28} {'Type':<14} {'Stat.':<24} {'VIF':>5}  "
      f"{'Granger':>6}  {'Models':<24}  {'Action'}")
sep = "  " + "─" * 115
print(sep)

for col in sorted(MODELLING_COLS):
    meta = VAR_META.get(col, ("—", "—", "—"))
    vtype, source, _ = meta
    stat  = get_stationarity(col)
    vif   = get_vif(col)
    gran  = "yes" if get_granger(col) else "no"
    models_str = get_models(col)

    # Determine modelling action
    if col in ALL_MODEL_VARS:
        action = "IN MODEL"
    elif col.endswith("_level"):
        action = "ref only"
    elif col in ("co_holiday_fill", "fomc_flag", "fomc_is_statement",
                 "fomc_rate_decision", "news_gap", "fomc_n_paragraphs"):
        action = "flag/control"
    else:
        action = "available"

    flag = "►" if action == "IN MODEL" else " "

    print(f"  {flag} {col:<27} {vtype:<14} {stat:<24} {vif:>5}  "
          f"{'yes' if gran=='yes' else 'no':>6}  {models_str:<24}  {action}")

    justif_rows.append({
        "variable": col, "type": vtype, "source": source,
        "stationarity": stat, "vif_full_set": vif,
        "granger_sig": gran, "models": models_str, "action": action,
    })

print(sep)
print(f"\n  ► = included in at least one econometric model")
print(f"\n  Variables in models: "
      f"{sum(1 for r in justif_rows if r['action']=='IN MODEL')}")
print(f"  Reference / level vars: "
      f"{sum(1 for r in justif_rows if r['action']=='ref only')}")
print(f"  Available but not in primary models: "
      f"{sum(1 for r in justif_rows if r['action']=='available')}")

# ─────────────────────────────────────────────
# FINAL COLUMN ORDER
# ─────────────────────────────────────────────
# Canonical order: date | US market | US rates | sentiment | FOMC |
#                  Colombia | flags | outliers | level refs

COL_ORDER = (
    ["date"] +
    # US returns & vol
    ["sp500_ret", "sp500_vol_30d", "vix_change",
     "dxy_ret", "brent_ret"] +
    # US rates (stationary)
    ["us10y_yield_diff", "us2y_yield_diff",
     "yield_spread_diff", "fedfunds_diff"] +
    # Sentiment
    ["sent_mean", "sent_neg_ratio", "sent_std",
     "sent_net_median", "sent_pos_ratio", "sent_shock_dummy",
     "sent_pos_mean", "sent_neg_mean", "sent_neu_mean", "n_articles"] +
    # FOMC
    ["fomc_doc_hawkish", "fomc_doc_sent_mean", "fomc_doc_sent_neg",
     "fomc_stmt_sent", "fomc_min_sent", "fomc_n_paragraphs",
     "fomc_flag", "fomc_is_statement", "fomc_rate_decision"] +
    # Colombia
    ["colcap_ret", "colcap_vol_30d",
     "usdcop_ret", "usdcop_vol_30d",
     "co_10y_yield_diff", "co_on_interbank_diff",
     "co_10y_change", "co_on_interbank_change"] +
    # Flags
    ["co_holiday_fill", "news_gap"] +
    # Outlier flags
    ["sp500_ret_outlier", "colcap_ret_outlier",
     "usdcop_ret_outlier", "dxy_ret_outlier", "brent_ret_outlier"] +
    # Level refs (not for modelling)
    ["us10y_yield_level", "us2y_yield_level", "yield_spread_level",
     "fedfunds_level", "co_10y_yield_level", "co_on_interbank_level"]
)

# Keep only columns that actually exist
final_cols = [c for c in COL_ORDER if c in df.columns]
# Add any remaining columns not in order
remaining = [c for c in df.columns if c not in final_cols]
final_df = df[final_cols + remaining].copy()

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
final_df.to_csv(f"{OUT}/master_dataset_final.csv", index=False)

justif_df = pd.DataFrame(justif_rows)
justif_df.to_csv(f"{OUT}/variable_justification.csv", index=False)

# ─────────────────────────────────────────────
# FORMATTED REPORT
# ─────────────────────────────────────────────
lines = [
    "=" * 72,
    "STEP 3.5 — FINAL DATASET CONSTRUCTION",
    "Thesis: US Financial Narrative Transmission to Colombian Markets",
    f"Source: master_sentiment_daily.csv  ({df.shape[0]} rows)",
    f"Output: master_dataset_final.csv    ({final_df.shape[0]} rows × {final_df.shape[1]} cols)",
    f"Date range: {final_df['date'].min().date()} → {final_df['date'].max().date()}",
    "=" * 72, "",
    "TASK 1 — STATIONARITY TRANSFORMATIONS",
    "─" * 50,
]
for new_col, src_col in DIFF_MAP.items():
    lines.append(f"  {new_col} = {src_col}.diff()")
lines += ["",
    "TASK 2 — DROPPED VARIABLES",
    "─" * 50,
]
for col in actually_dropped:
    lines.append(f"  DROPPED: {col}")
for old, new in LEVEL_RENAME.items():
    lines.append(f"  RENAMED: {old} → {new}  (reference only)")
lines += ["",
    "TASK 3 — MODEL VARIABLE SETS",
    "─" * 50,
]
for mname, mvars in models_map.items():
    lines.append(f"\n  {mname}:")
    for v in mvars:
        lines.append(f"    {v}")

lines += ["",
    "TASK 4 — QUALITY CHECKS",
    "─" * 50,
    f"  Shape      : {final_df.shape[0]} rows × {final_df.shape[1]} columns",
    f"  Date range : {final_df['date'].min().date()} → {final_df['date'].max().date()}",
    f"  Duplicates : {dupes}",
    f"  All model vars present: {'YES' if all_ok else 'NO — see warnings above'}",
    "",
    "NaN counts (model vars):",
]
for v in ALL_MODEL_VARS:
    if v in final_df.columns:
        n = int(final_df[v].isnull().sum())
        lines.append(f"  {v:<28} {n:>5} NaN")

lines += ["",
    "TASK 5 — VARIABLE JUSTIFICATION",
    "─" * 50,
    f"  {'Variable':<28} {'Stationary':<24} {'VIF':>5}  {'Granger':>7}  {'Models':<22}  Action",
    "  " + "─" * 100,
]
for r in justif_rows:
    flag = "►" if r["action"] == "IN MODEL" else " "
    lines.append(
        f"  {flag} {r['variable']:<27} {r['stationarity']:<24} "
        f"{r['vif_full_set']:>5}  {r['granger_sig']:>7}  "
        f"{r['models']:<22}  {r['action']}"
    )

lines += ["",
    "─" * 72,
    "FINAL COLUMN ORDER (master_dataset_final.csv):",
    "─" * 72,
]
for i, c in enumerate(final_df.columns):
    is_model = "◄" if c in ALL_MODEL_VARS else ""
    lines.append(f"  {i+1:>3}.  {c:<30}  {is_model}")

lines += ["",
    "=" * 72,
    "FILES SAVED",
    "=" * 72,
    f"  {OUT}/master_dataset_final.csv",
    f"  {OUT}/variable_justification.csv",
    f"  {OUT}/step_3_5_final_report.txt",
    "",
]

with open(f"{OUT}/step_3_5_final_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# ─────────────────────────────────────────────
# FINAL COLUMN LIST
# ─────────────────────────────────────────────
print(f"\n\n{'='*72}")
print("FINAL COLUMN LIST — master_dataset_final.csv")
print(f"{'='*72}")
print(f"\n  {'#':>3}  {'Column':<30}  {'In Model?'}")
print(f"  {'─'*3}  {'─'*30}  {'─'*15}")

groups_display = [
    ("date",             ["date"]),
    ("US returns/vol",   ["sp500_ret","sp500_vol_30d","vix_change","dxy_ret","brent_ret"]),
    ("US rates (diff)",  ["us10y_yield_diff","us2y_yield_diff","yield_spread_diff","fedfunds_diff"]),
    ("sentiment",        ["sent_mean","sent_neg_ratio","sent_std","sent_net_median",
                          "sent_pos_ratio","sent_shock_dummy","sent_pos_mean",
                          "sent_neg_mean","sent_neu_mean","n_articles"]),
    ("FOMC",             ["fomc_doc_hawkish","fomc_doc_sent_mean","fomc_doc_sent_neg",
                          "fomc_stmt_sent","fomc_min_sent","fomc_n_paragraphs",
                          "fomc_flag","fomc_is_statement","fomc_rate_decision"]),
    ("Colombia",         ["colcap_ret","colcap_vol_30d","usdcop_ret","usdcop_vol_30d",
                          "co_10y_yield_diff","co_on_interbank_diff",
                          "co_10y_change","co_on_interbank_change"]),
    ("flags",            ["co_holiday_fill","news_gap"]),
    ("outlier flags",    ["sp500_ret_outlier","colcap_ret_outlier","usdcop_ret_outlier",
                          "dxy_ret_outlier","brent_ret_outlier"]),
    ("level refs",       ["us10y_yield_level","us2y_yield_level","yield_spread_level",
                          "fedfunds_level","co_10y_yield_level","co_on_interbank_level"]),
]

i = 1
for grp, cols in groups_display:
    present = [c for c in cols if c in final_df.columns]
    if not present:
        continue
    print(f"\n  ── {grp} ──")
    for c in present:
        model_mark = "◄ model" if c in ALL_MODEL_VARS else ("ref" if c.endswith("_level") else "")
        print(f"  {i:>3}.  {c:<30}  {model_mark}")
        i += 1

extra = [c for c in final_df.columns if c not in [col for _, cols in groups_display for col in cols]]
if extra:
    print(f"\n  ── other ──")
    for c in extra:
        print(f"  {i:>3}.  {c:<30}")
        i += 1

print(f"\n  Total columns: {len(final_df.columns)}")

print(f"\n\n{'='*72}")
print("FILES SAVED")
print(f"{'='*72}")
print(f"  {OUT}/master_dataset_final.csv     "
      f"({final_df.shape[0]} rows × {final_df.shape[1]} cols)")
print(f"  {OUT}/variable_justification.csv  ({len(justif_df)} variables documented)")
print(f"  {OUT}/step_3_5_final_report.txt")
print(f"\nStep 3.5 complete. Dataset ready for Phase 4.")
