"""
Step 4.2 — Vector Autoregression (VAR) Model
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

DATA_PATH = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/master_dataset_final.csv"
OUT_DIR   = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/"

SEP = "=" * 72

# ─────────────────────────────────────────────────────────────
# TASK 1 — VARIABLE SELECTION AND ORDERING
# ─────────────────────────────────────────────────────────────
print(SEP)
print("TASK 1 — VARIABLE SELECTION & DATA PREP")
print(SEP)

# Cholesky ordering: most exogenous → most endogenous
VAR_VARS = [
    "sent_mean",        # 1 — narrative (most exogenous)
    "sent_neg_ratio",   # 2 — negativity intensity
    "fomc_doc_hawkish", # 3 — FOMC institutional tone
    "vix_change",       # 4 — US volatility signal
    "sp500_ret",        # 5 — US equity market
    "dxy_ret",          # 6 — US dollar
    "colcap_ret",       # 7 — Colombia (most endogenous)
]

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

df_var = df[["date"] + VAR_VARS].dropna().copy()
df_var = df_var.set_index("date")

N = len(df_var)
print(f"Variables (Cholesky order): {VAR_VARS}")
print(f"Complete cases: {N} observations (dropped {len(df) - N})")
print(f"Sample: {df_var.index.min().date()} → {df_var.index.max().date()}\n")

print("Descriptive statistics:")
print(df_var.describe().round(6).to_string())

# ─────────────────────────────────────────────────────────────
# TASK 2 — LAG ORDER SELECTION
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 2 — LAG ORDER SELECTION")
print(SEP)

model_select = VAR(df_var)
lag_results  = model_select.select_order(maxlags=10)

print(lag_results.summary())

aic_lag  = lag_results.aic
bic_lag  = lag_results.bic
hqic_lag = lag_results.hqic
fpe_lag  = lag_results.fpe

print(f"\nAIC  optimal lag: {aic_lag}")
print(f"BIC  optimal lag: {bic_lag}")
print(f"HQIC optimal lag: {hqic_lag}")
print(f"FPE  optimal lag: {fpe_lag}")

# Use BIC (more parsimonious for daily data) if AIC != BIC
# If BIC selects 0 (degenerate — no dynamics), fall back to AIC or minimum 1
if bic_lag == 0:
    optimal_lag = max(aic_lag, 1)
    print(f"\n→ BIC selected 0 lags (degenerate); falling back to AIC={aic_lag} → using {optimal_lag} lag(s)")
elif aic_lag != bic_lag:
    optimal_lag = bic_lag
    print(f"\n→ AIC/BIC disagree: AIC={aic_lag}, BIC={bic_lag}; using BIC={bic_lag}")
else:
    optimal_lag = aic_lag
    print(f"\n→ AIC=BIC={optimal_lag}; selected lag order: {optimal_lag}")
print(f"  Final selected lag order: {optimal_lag}")

# ─────────────────────────────────────────────────────────────
# TASK 3 — VAR ESTIMATION
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print(f"TASK 3 — VAR({optimal_lag}) ESTIMATION")
print(SEP)

var_model  = VAR(df_var)
var_result = var_model.fit(optimal_lag)

print(var_result.summary())

# ── Key equations summary ──
print(f"\n{'─'*72}")
print("KEY EQUATIONS SUMMARY")
print(f"{'─'*72}")

def var_eq_r2(var_res, eq_name, y_data):
    """Compute R² for a single VAR equation from residuals."""
    resid = var_res.resid[eq_name]
    y_eq  = y_data[eq_name].iloc[var_res.k_ar:]
    ss_res = (resid ** 2).sum()
    ss_tot = ((y_eq - y_eq.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

for eq_name in ["colcap_ret", "sp500_ret", "sent_mean"]:
    print(f"\n=== Equation: {eq_name} ===")
    params  = var_result.params[eq_name]
    stderr  = var_result.stderr[eq_name]
    tvalues = var_result.tvalues[eq_name]
    pvalues = var_result.pvalues[eq_name]

    r2 = var_eq_r2(var_result, eq_name, df_var)

    # Filter: const + lags of all sentiment vars + sp500_ret lags + own lags
    focus_patterns = ["const", "sent_mean", "sent_neg_ratio", eq_name, "sp500_ret"]
    focus_vars = [v for v in params.index
                  if any(p in v for p in focus_patterns)]

    print(f"  R² = {r2:.4f}")
    print(f"\n  {'Variable':<30} {'Coef':>10} {'SE':>10} {'t':>7} {'p':>8}  sig")
    print(f"  {'-'*72}")
    for v in focus_vars:
        sig = ""
        if pvalues[v] < 0.01:   sig = "***"
        elif pvalues[v] < 0.05: sig = "**"
        elif pvalues[v] < 0.10: sig = "*"
        print(f"  {v:<30} {params[v]:>10.5f} {stderr[v]:>10.5f} "
              f"{tvalues[v]:>7.3f} {pvalues[v]:>8.4f}  {sig}")

# ─────────────────────────────────────────────────────────────
# TASK 4 — STABILITY CHECK
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 4 — VAR STABILITY CHECK")
print(SEP)

roots  = var_result.roots          # eigenvalues of companion matrix
moduli = np.abs(roots)
# statsmodels convention: stability requires ALL eigenvalue moduli < 1
is_stable = bool(var_result.is_stable(verbose=False))

print(f"\nEigenvalue moduli of companion matrix (n={len(moduli)}, showing top 10):")
sorted_pairs = sorted(zip(moduli, roots), key=lambda x: -x[0])
for i, (m, r) in enumerate(sorted_pairs[:10]):
    flag = " ← OUTSIDE unit circle" if m >= 1.0 else " ✓"
    print(f"  [{i+1:2d}] modulus = {m:.6f}   eigenvalue = {r:.6f}{flag}")
if len(moduli) > 10:
    min_mod = min(moduli)
    print(f"  ...  (min modulus = {min_mod:.6f})")

print(f"\n→ VAR system is_stable(): {'STABLE ✓' if is_stable else 'UNSTABLE ✗'}")
if not is_stable:
    print(f"  NOTE: Instability may reflect near-multicollinearity (corr(sent_mean,sent_neg_ratio)=−0.78)")
    print(f"  and/or sparse fomc_doc_hawkish (mean=0.015). Granger and FEVD results")
    print(f"  interpreted with caution; see Step 4.3 for restricted/bivariate specifications.")

# ─────────────────────────────────────────────────────────────
# TASK 5 — GRANGER CAUSALITY (block tests in VAR)
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 5 — GRANGER CAUSALITY (Block tests in VAR system)")
print(SEP)

gc_tests = [
    ("sent_mean",      "sp500_ret",   "sent_mean → sp500_ret"),
    ("sent_mean",      "colcap_ret",  "sent_mean → colcap_ret"),
    ("sent_neg_ratio", "colcap_ret",  "sent_neg_ratio → colcap_ret"),
    ("sp500_ret",      "colcap_ret",  "sp500_ret → colcap_ret"),
]

gc_rows = []
print(f"\n  {'Test':<35} {'Chi²':>8} {'df':>4} {'p-value':>10}  sig")
print(f"  {'-'*65}")

for cause, effect, label in gc_tests:
    try:
        res = var_result.test_causality(effect, causing=cause, kind="wald")
        chi2  = res.test_statistic
        df_gc = res.df
        pval  = res.pvalue
        sig = ""
        if pval < 0.01:   sig = "***"
        elif pval < 0.05: sig = "**"
        elif pval < 0.10: sig = "*"
        print(f"  {label:<35} {chi2:>8.3f} {df_gc:>4} {pval:>10.4f}  {sig}")
        gc_rows.append({"Test": label, "Chi2": round(chi2,4),
                        "df": df_gc, "p_value": round(pval,4), "sig": sig})
    except Exception as e:
        print(f"  {label:<35} ERROR: {e}")

# Joint test: all → colcap_ret
print(f"\n  {'Joint test: ALL → colcap_ret':<35}", end=" ")
try:
    joint_res = var_result.test_causality(
        "colcap_ret",
        causing=[v for v in VAR_VARS if v != "colcap_ret"],
        kind="wald"
    )
    chi2  = joint_res.test_statistic
    df_gc = joint_res.df
    pval  = joint_res.pvalue
    sig = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.10 else ""))
    print(f"{chi2:>8.3f} {df_gc:>4} {pval:>10.4f}  {sig}")
    gc_rows.append({"Test": "ALL → colcap_ret", "Chi2": round(chi2,4),
                    "df": df_gc, "p_value": round(pval,4), "sig": sig})
except Exception as e:
    print(f"ERROR: {e}")

print("\nSignificance: *** p<0.01  ** p<0.05  * p<0.10")

# ─────────────────────────────────────────────────────────────
# TASK 6 — IMPULSE RESPONSE FUNCTIONS (IRF)
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 6 — IMPULSE RESPONSE FUNCTIONS (Cholesky, 10-day horizon)")
print(SEP)

HORIZON = 10
N_BOOT  = 1000

irf = var_result.irf(HORIZON)

# Bootstrap CIs — catch if it fails
try:
    irf_ci = var_result.irf(HORIZON)
    irf_ci.errband_mc(orth=True, repl=N_BOOT, signif=0.05, seed=42)
    use_boot = True
    print(f"  Bootstrap CIs computed ({N_BOOT} replications)")
except Exception as e:
    use_boot = False
    print(f"  Bootstrap CI unavailable ({e}); reporting point estimates only")

# Map variable names → indices
var_idx = {v: i for i, v in enumerate(VAR_VARS)}

irf_pairs = [
    ("sent_mean",      "sp500_ret",  "a"),
    ("sent_mean",      "colcap_ret", "b"),
    ("sent_neg_ratio", "sp500_ret",  "c"),
    ("sent_neg_ratio", "colcap_ret", "d"),
    ("sp500_ret",      "colcap_ret", "e"),
]

report_days = [0, 1, 2, 3, 5, 10]
irf_rows    = []

# Orthogonalized IRF array: shape (horizon+1, n_vars, n_vars)
# irf.orth_irfs[h, response_idx, shock_idx]
orth_irfs = irf.orth_irfs

for shock_name, resp_name, label in irf_pairs:
    s_idx = var_idx[shock_name]
    r_idx = var_idx[resp_name]

    print(f"\n  [{label}] Shock: {shock_name}  →  Response: {resp_name}")
    print(f"  {'Day':<6} {'IRF':>12}  {'Sig?'}")
    print(f"  {'-'*35}")

    cum_resp = 0.0
    for h in range(HORIZON + 1):
        pt = orth_irfs[h, r_idx, s_idx]
        cum_resp += pt
        if h in report_days:
            print(f"  {h:<6} {pt:>12.7f}")
            irf_rows.append({
                "pair": f"{shock_name}_to_{resp_name}",
                "shock": shock_name,
                "response": resp_name,
                "horizon": h,
                "irf": round(pt, 8),
            })

    print(f"  Cumulative (days 0-10): {cum_resp:.7f}")

# ─────────────────────────────────────────────────────────────
# TASK 7 — FORECAST ERROR VARIANCE DECOMPOSITION (FEVD)
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 7 — FORECAST ERROR VARIANCE DECOMPOSITION (FEVD)")
print(SEP)

fevd = var_result.fevd(10)
fevd_arr = fevd.decomp   # shape: (n_vars, horizon, n_vars)
                          # [var_idx, horizon_idx, shock_idx]

col_idx = var_idx["colcap_ret"]

fevd_rows = []
horizons_report = [1, 5, 10]

print(f"\n  FEVD of colcap_ret — % of forecast error variance explained by:")
print(f"\n  {'Variable':<20}", end="")
for h in horizons_report:
    print(f"  {'h='+str(h):>8}", end="")
print()
print(f"  {'-'*55}")

for shock_name in VAR_VARS:
    s_idx = var_idx[shock_name]
    print(f"  {shock_name:<20}", end="")
    for h in horizons_report:
        pct = fevd_arr[col_idx, h - 1, s_idx] * 100
        print(f"  {pct:>7.2f}%", end="")
        fevd_rows.append({"response": "colcap_ret", "shock": shock_name,
                          "horizon": h, "pct_variance": round(pct, 4)})
    print()

# Row sums (should equal 100%)
print(f"\n  {'TOTAL':<20}", end="")
for h in horizons_report:
    total = sum(fevd_arr[col_idx, h-1, :]) * 100
    print(f"  {total:>7.2f}%", end="")
print()

# Sentiment contribution
print(f"\n  Sentiment variables (sent_mean + sent_neg_ratio) contribution:")
for h in horizons_report:
    sm_pct  = fevd_arr[col_idx, h-1, var_idx["sent_mean"]] * 100
    snr_pct = fevd_arr[col_idx, h-1, var_idx["sent_neg_ratio"]] * 100
    print(f"  h={h}: sent_mean={sm_pct:.2f}%  sent_neg_ratio={snr_pct:.2f}%  combined={sm_pct+snr_pct:.2f}%")

# Full FEVD table (all variables × all horizons)
print(f"\n  Full FEVD table (all equations × all horizons):")
print(fevd.summary())

# ─────────────────────────────────────────────────────────────
# TASK 8 — SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 8 — SAVING OUTPUTS")
print(SEP)

# ── var_results.txt ──
with open(OUT_DIR + "var_results.txt", "w") as f:
    f.write("=" * 72 + "\n")
    f.write("STEP 4.2 — VAR MODEL RESULTS\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 72 + "\n\n")
    f.write(f"Variables (Cholesky order): {VAR_VARS}\n")
    f.write(f"Observations: {N}  |  Optimal lag (BIC): {optimal_lag}\n")
    f.write(f"Sample: {df_var.index.min().date()} → {df_var.index.max().date()}\n\n")
    f.write("─── LAG SELECTION ───\n")
    f.write(str(lag_results.summary()))
    f.write(f"\n\n─── VAR({optimal_lag}) ESTIMATION ───\n")
    f.write(str(var_result.summary()))
    f.write(f"\n\n─── STABILITY ───\n")
    f.write(f"Stable: {is_stable}\n")
    for i, (r, m) in enumerate(sorted(zip(roots, moduli), key=lambda x: -x[1])):
        f.write(f"  [{i+1:2d}] modulus={m:.6f}  eigenvalue={r:.6f}\n")
    f.write(f"\n─── GRANGER CAUSALITY ───\n")
    for row in gc_rows:
        f.write(f"  {row['Test']:<35} Chi2={row['Chi2']:.4f}  df={row['df']}  p={row['p_value']:.4f}  {row['sig']}\n")

# ── var_irf_values.csv ──
pd.DataFrame(irf_rows).to_csv(OUT_DIR + "var_irf_values.csv", index=False)

# ── var_fevd_table.csv ──
pd.DataFrame(fevd_rows).to_csv(OUT_DIR + "var_fevd_table.csv", index=False)

# ── step_4_2_var_report.txt ──
with open(OUT_DIR + "step_4_2_var_report.txt", "w") as f:
    f.write("=" * 72 + "\n")
    f.write("STEP 4.2 — VAR MODEL FORMATTED REPORT\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 72 + "\n\n")

    f.write("1. DATA SUMMARY\n")
    f.write(f"   N = {N} trading days  |  {df_var.index.min().date()} to {df_var.index.max().date()}\n")
    f.write(f"   Variables (Cholesky): {', '.join(VAR_VARS)}\n\n")

    f.write("2. OPTIMAL LAG ORDER\n")
    f.write(f"   AIC={aic_lag}  BIC={bic_lag}  HQIC={hqic_lag}  FPE={fpe_lag}\n")
    f.write(f"   Selected: {optimal_lag} lag(s)  (BIC criterion)\n\n")

    f.write("3. VAR STABILITY\n")
    f.write(f"   {'STABLE' if is_stable else 'UNSTABLE'} — "
            f"max eigenvalue modulus = {max(moduli):.6f}\n\n")

    f.write("4. EQUATION R² SUMMARY\n")
    for vn in VAR_VARS:
        r2 = var_eq_r2(var_result, vn, df_var)
        f.write(f"   {vn:<22}: R² = {r2:.4f}\n")
    f.write("\n")

    f.write("5. GRANGER CAUSALITY\n")
    f.write(f"   {'Test':<35} {'Chi²':>8} {'df':>4} {'p':>8}  sig\n")
    f.write(f"   {'-'*60}\n")
    for row in gc_rows:
        f.write(f"   {row['Test']:<35} {row['Chi2']:>8.3f} {row['df']:>4} {row['p_value']:>8.4f}  {row['sig']}\n")
    f.write("\n")

    f.write("6. IRF SUMMARY (key pairs)\n")
    irf_df = pd.DataFrame(irf_rows)
    for pair_label, pair_df in irf_df.groupby("pair"):
        shock = pair_df["shock"].iloc[0]
        resp  = pair_df["response"].iloc[0]
        cum   = pair_df["irf"].sum()
        f.write(f"   {shock} → {resp}  |  cum(0-10)={cum:.6f}\n")
        for _, row in pair_df.iterrows():
            f.write(f"      h={int(row['horizon'])}: {row['irf']:>12.7f}\n")
    f.write("\n")

    f.write("7. FEVD — colcap_ret decomposition\n")
    f.write(f"   {'Variable':<22} {'h=1':>8} {'h=5':>8} {'h=10':>8}\n")
    f.write(f"   {'-'*50}\n")
    fevd_df = pd.DataFrame(fevd_rows)
    for shock_name in VAR_VARS:
        sub = fevd_df[fevd_df["shock"] == shock_name]
        vals = {row["horizon"]: row["pct_variance"] for _, row in sub.iterrows()}
        f.write(f"   {shock_name:<22} {vals.get(1,0):>7.2f}% {vals.get(5,0):>7.2f}% {vals.get(10,0):>7.2f}%\n")

print(f"  → {OUT_DIR}var_results.txt")
print(f"  → {OUT_DIR}var_irf_values.csv")
print(f"  → {OUT_DIR}var_fevd_table.csv")
print(f"  → {OUT_DIR}step_4_2_var_report.txt")

# ── save residuals & IRF plots ──
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # IRF plots for key pairs
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()

    plot_pairs = [
        ("sent_mean",      "sp500_ret",  "a"),
        ("sent_mean",      "colcap_ret", "b"),
        ("sent_neg_ratio", "sp500_ret",  "c"),
        ("sent_neg_ratio", "colcap_ret", "d"),
        ("sp500_ret",      "colcap_ret", "e"),
    ]

    days = np.arange(HORIZON + 1)
    for ax_i, (shock_name, resp_name, lab) in enumerate(plot_pairs):
        s_idx = var_idx[shock_name]
        r_idx = var_idx[resp_name]
        vals  = [orth_irfs[h, r_idx, s_idx] for h in range(HORIZON + 1)]

        axes[ax_i].plot(days, vals, color="steelblue", linewidth=1.8, marker="o", ms=4)
        axes[ax_i].axhline(0, color="red", linestyle="--", linewidth=1)
        axes[ax_i].set_title(f"[{lab}] {shock_name} → {resp_name}", fontsize=10)
        axes[ax_i].set_xlabel("Trading days")
        axes[ax_i].set_ylabel("Response")
        axes[ax_i].grid(True, alpha=0.3)

    # hide last empty axis
    axes[-1].set_visible(False)
    plt.suptitle("Orthogonalized IRFs — VAR System", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR + "var_irf_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {OUT_DIR}var_irf_plots.png")
except Exception as e:
    print(f"  IRF plot skipped: {e}")

print(f"\n{SEP}")
print("STEP 4.2 COMPLETE")
print(SEP)
