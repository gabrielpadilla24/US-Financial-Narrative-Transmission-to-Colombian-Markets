"""
Step 4.1 — OLS Baseline Regression
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/master_dataset_final.csv"
OUT_DIR   = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/"

# ─────────────────────────────────────────────
# TASK 1 — LOAD & MODEL VARIABLES
# ─────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

MODEL_VARS = [
    "sp500_ret",
    "sent_mean",
    "sent_neg_ratio",
    "vix_change",
    "dxy_ret",
    "brent_ret",
    "fedfunds_diff",
    "fomc_doc_hawkish",
]

df_model = df[MODEL_VARS].dropna().copy()
print(f"Complete cases: {len(df_model)} observations (dropped {len(df) - len(df_model)})")
print(f"Date range in model sample: {df.loc[df_model.index, 'date'].min()} to {df.loc[df_model.index, 'date'].max()}\n")

# ─────────────────────────────────────────────
# TASK 2 — OLS ESTIMATION (SPEC A)
# ─────────────────────────────────────────────
Y = df_model["sp500_ret"]
X_A = sm.add_constant(df_model[[
    "sent_mean", "sent_neg_ratio", "vix_change",
    "dxy_ret", "brent_ret", "fedfunds_diff", "fomc_doc_hawkish"
]])

model_A = sm.OLS(Y, X_A).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

print("=" * 70)
print("SPEC A — FULL MODEL (HAC SE, 5 lags)")
print("=" * 70)
print(model_A.summary())

# ─────────────────────────────────────────────
# TASK 3 — DIAGNOSTIC TESTS
# ─────────────────────────────────────────────
resid  = model_A.resid
fitted = model_A.fittedvalues

# 3a. Breusch-Pagan
bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(resid, X_A)
print("\n─── 3a. Breusch-Pagan Test (Heteroskedasticity) ───")
print(f"  LM statistic : {bp_lm:.4f}")
print(f"  LM p-value   : {bp_p:.4f}")
print(f"  F statistic  : {bp_f:.4f}")
print(f"  F p-value    : {bp_fp:.4f}")
if bp_p < 0.05:
    print("  → Heteroskedasticity detected (HAC SEs are appropriate)")
else:
    print("  → No significant heteroskedasticity")

# 3b. Durbin-Watson
dw = durbin_watson(resid)
print(f"\n─── 3b. Durbin-Watson Statistic ───")
print(f"  DW = {dw:.4f}")
if dw < 1.5:
    print("  → Positive autocorrelation present (HAC SEs are appropriate)")
elif dw > 2.5:
    print("  → Negative autocorrelation present")
else:
    print("  → No strong autocorrelation detected")

# 3c. Jarque-Bera
jb_stat, jb_p, jb_skew, jb_kurt = jarque_bera(resid)
print(f"\n─── 3c. Jarque-Bera Test (Normality) ───")
print(f"  JB statistic : {jb_stat:.4f}")
print(f"  p-value      : {jb_p:.4f}")
print(f"  Skewness     : {jb_skew:.4f}")
print(f"  Excess Kurt  : {jb_kurt:.4f}")
if jb_p < 0.05:
    print("  → Residuals are non-normal (typical for daily returns; OLS still consistent)")
else:
    print("  → Residuals are approximately normal")

# 3d. RESET test
reset_result = linear_reset(model_A, power=2, use_f=True)
print(f"\n─── 3d. RESET Test (Functional Form) ───")
print(f"  F statistic : {reset_result.statistic:.4f}")
print(f"  p-value     : {reset_result.pvalue:.4f}")
if reset_result.pvalue < 0.05:
    print("  → Functional form misspecification detected")
else:
    print("  → No functional form misspecification")

# 3e. Residual summary stats
print(f"\n─── 3e. Residual Summary Statistics ───")
print(f"  Mean   : {resid.mean():.6f}")
print(f"  Std    : {resid.std():.6f}")
print(f"  Min    : {resid.min():.6f}")
print(f"  Max    : {resid.max():.6f}")
print(f"  25th % : {np.percentile(resid, 25):.6f}")
print(f"  75th % : {np.percentile(resid, 75):.6f}")

# Save residuals vs fitted plot
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Residuals vs Fitted
    axes[0].scatter(fitted, resid, alpha=0.4, s=10, color="steelblue")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Fitted Values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Fitted (Spec A)")

    # QQ-plot
    sm.qqplot(resid, line="s", ax=axes[1], alpha=0.4)
    axes[1].set_title("Q-Q Plot of Residuals (Spec A)")

    plt.tight_layout()
    plot_path = OUT_DIR + "ols_residuals_plot.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n  Residuals plot saved → {plot_path}")
except Exception as e:
    print(f"\n  Plot skipped: {e}")

# ─────────────────────────────────────────────
# TASK 4 — ALTERNATIVE SPECIFICATIONS
# ─────────────────────────────────────────────
def run_spec(label, xcols, Y=Y, df=df_model):
    X = sm.add_constant(df[xcols])
    m = sm.OLS(Y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    sent_vars = [c for c in xcols if "sent" in c]
    results = {
        "Spec": label,
        "N": int(m.nobs),
        "R2": round(m.rsquared, 4),
        "Adj_R2": round(m.rsquared_adj, 4),
        "AIC": round(m.aic, 2),
        "BIC": round(m.bic, 2),
    }
    for sv in sent_vars:
        results[f"coef_{sv}"] = round(m.params[sv], 6)
        results[f"pval_{sv}"] = round(m.pvalues[sv], 4)
    return results, m

BASE_CONTROLS = ["vix_change", "dxy_ret", "brent_ret", "fedfunds_diff"]

# Spec A (already run)
spec_A_row, _ = run_spec(
    "A: Full",
    ["sent_mean", "sent_neg_ratio"] + BASE_CONTROLS + ["fomc_doc_hawkish"]
)

# Spec B: drop fomc_doc_hawkish
spec_B_row, model_B = run_spec(
    "B: No FOMC",
    ["sent_mean", "sent_neg_ratio"] + BASE_CONTROLS
)

# Spec C: sent_neg_ratio only
spec_C_row, model_C = run_spec(
    "C: neg_ratio only",
    ["sent_neg_ratio"] + BASE_CONTROLS + ["fomc_doc_hawkish"]
)

# Spec D: sent_mean only
spec_D_row, model_D = run_spec(
    "D: sent_mean only",
    ["sent_mean"] + BASE_CONTROLS + ["fomc_doc_hawkish"]
)

comparison = pd.DataFrame([spec_A_row, spec_B_row, spec_C_row, spec_D_row])
print("\n" + "=" * 70)
print("TASK 4 — SPECIFICATION COMPARISON TABLE")
print("=" * 70)
print(comparison.to_string(index=False))

# ─────────────────────────────────────────────
# TASK 5 — ECONOMIC INTERPRETATION
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("TASK 5 — ECONOMIC INTERPRETATION (Spec A)")
print("=" * 70)

std_y   = Y.std()
std_sm  = df_model["sent_mean"].std()
std_snr = df_model["sent_neg_ratio"].std()
std_vix = df_model["vix_change"].std()

coef_sm  = model_A.params["sent_mean"]
coef_snr = model_A.params["sent_neg_ratio"]
coef_vix = model_A.params["vix_change"]

beta_sm  = coef_sm  * std_sm  / std_y * 100
beta_snr = coef_snr * std_snr / std_y * 100
beta_vix = coef_vix * std_vix / std_y * 100

print(f"  std(sp500_ret)     = {std_y:.6f}")
print(f"  std(sent_mean)     = {std_sm:.6f}")
print(f"  std(sent_neg_ratio)= {std_snr:.6f}")
print(f"  std(vix_change)    = {std_vix:.6f}\n")
print(f"  1 SD sent_mean     → {beta_sm:+.2f}% of sp500_ret SD")
print(f"  1 SD sent_neg_ratio→ {beta_snr:+.2f}% of sp500_ret SD")
print(f"  1 SD vix_change    → {beta_vix:+.2f}% of sp500_ret SD (benchmark)")

# ─────────────────────────────────────────────
# TASK 6 — SAVE OUTPUTS
# ─────────────────────────────────────────────

# ols_results.txt
with open(OUT_DIR + "ols_results.txt", "w") as f:
    f.write("=" * 70 + "\n")
    f.write("STEP 4.1 — OLS BASELINE REGRESSION RESULTS\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 70 + "\n\n")
    f.write(str(model_A.summary()))
    f.write("\n\n─── DIAGNOSTIC TESTS ───\n")
    f.write(f"Breusch-Pagan LM stat: {bp_lm:.4f}  p-value: {bp_p:.4f}\n")
    f.write(f"Durbin-Watson: {dw:.4f}\n")
    f.write(f"Jarque-Bera stat: {jb_stat:.4f}  p-value: {jb_p:.4f}  Skew: {jb_skew:.4f}  Kurt: {jb_kurt:.4f}\n")
    f.write(f"RESET F-stat: {reset_result.statistic:.4f}  p-value: {reset_result.pvalue:.4f}\n")

# ols_comparison_table.csv
comparison.to_csv(OUT_DIR + "ols_comparison_table.csv", index=False)

# step_4_1_ols_report.txt
params   = model_A.params
hac_se   = model_A.bse
tvals    = model_A.tvalues
pvals    = model_A.pvalues
ci       = model_A.conf_int()

with open(OUT_DIR + "step_4_1_ols_report.txt", "w") as f:
    f.write("=" * 70 + "\n")
    f.write("STEP 4.1 — OLS BASELINE REGRESSION REPORT\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 70 + "\n\n")

    f.write(f"Dependent Variable : sp500_ret\n")
    f.write(f"Observations       : {int(model_A.nobs)}\n")
    f.write(f"R-squared          : {model_A.rsquared:.4f}\n")
    f.write(f"Adjusted R-squared : {model_A.rsquared_adj:.4f}\n")
    f.write(f"F-statistic (HAC)  : {model_A.fvalue:.4f}  p-value: {model_A.f_pvalue:.4f}\n")
    f.write(f"AIC                : {model_A.aic:.2f}\n")
    f.write(f"BIC                : {model_A.bic:.2f}\n\n")

    header = f"{'Variable':<20} {'Coef':>10} {'HAC SE':>10} {'t-stat':>8} {'p-val':>8} {'CI_low':>10} {'CI_high':>10}\n"
    f.write(header)
    f.write("-" * 80 + "\n")
    for var in params.index:
        sig = ""
        if pvals[var] < 0.01:  sig = "***"
        elif pvals[var] < 0.05: sig = "**"
        elif pvals[var] < 0.10: sig = "*"
        f.write(
            f"{var:<20} {params[var]:>10.5f} {hac_se[var]:>10.5f} "
            f"{tvals[var]:>8.3f} {pvals[var]:>8.4f} "
            f"{ci.loc[var,0]:>10.5f} {ci.loc[var,1]:>10.5f} {sig}\n"
        )
    f.write("\nSignificance: *** p<0.01  ** p<0.05  * p<0.10\n\n")

    f.write("─── DIAGNOSTIC TESTS ───\n")
    f.write(f"Breusch-Pagan (Heteroskedasticity): LM={bp_lm:.4f}, p={bp_p:.4f}\n")
    f.write(f"Durbin-Watson (Autocorrelation)   : DW={dw:.4f}\n")
    f.write(f"Jarque-Bera (Normality)           : JB={jb_stat:.4f}, p={jb_p:.4f}\n")
    f.write(f"RESET (Functional Form)           : F={reset_result.statistic:.4f}, p={reset_result.pvalue:.4f}\n\n")

    f.write("─── ECONOMIC INTERPRETATION ───\n")
    f.write(f"1 SD sent_mean      → {beta_sm:+.2f}% of sp500_ret std dev\n")
    f.write(f"1 SD sent_neg_ratio → {beta_snr:+.2f}% of sp500_ret std dev\n")
    f.write(f"1 SD vix_change     → {beta_vix:+.2f}% of sp500_ret std dev (benchmark)\n\n")

    f.write("─── SPECIFICATION COMPARISON ───\n")
    f.write(comparison.to_string(index=False))
    f.write("\n")

print("\n" + "=" * 70)
print("OUTPUTS SAVED")
print("=" * 70)
print(f"  → {OUT_DIR}ols_results.txt")
print(f"  → {OUT_DIR}ols_comparison_table.csv")
print(f"  → {OUT_DIR}step_4_1_ols_report.txt")
print(f"  → {OUT_DIR}ols_residuals_plot.png")
