"""
Step 6.1 — Sub-sample Robustness Analysis
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from scipy import stats, optimize
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv("master_dataset_final.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)
print("=" * 76)
print("STEP 6.1 — SUB-SAMPLE ROBUSTNESS ANALYSIS")
print("=" * 76)

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — DEFINE SUBSAMPLES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 76)
print("TASK 1 — SUBSAMPLE DEFINITIONS")
print("─" * 76)

crisis_windows = [
    ("COVID",   "2020-01-20", "2020-05-15"),
    ("Ukraine", "2022-01-10", "2022-04-15"),
    ("SVB",     "2023-01-25", "2023-04-25"),
    ("Tariff",  "2025-02-17", "2025-05-16"),
]

crisis_mask = pd.Series(False, index=df.index)
for name, start, end in crisis_windows:
    win = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
    n_win = win.sum()
    print(f"  {name:10s}: {start} → {end}  ({n_win} trading days)")
    crisis_mask |= win

df_crisis   = df[crisis_mask].copy().reset_index(drop=True)
df_tranquil = df[~crisis_mask].copy().reset_index(drop=True)

N_total   = len(df)
N_crisis  = len(df_crisis)
N_tranquil= len(df_tranquil)
print(f"\n  Total sample : {N_total:5d} rows")
print(f"  Crisis       : {N_crisis:5d} rows  ({100*N_crisis/N_total:.1f}%)")
print(f"  Tranquil     : {N_tranquil:5d} rows  ({100*N_tranquil/N_total:.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
OLS_COLS  = ["sent_mean", "sent_neg_ratio", "vix_change",
             "dxy_ret", "brent_ret", "fedfunds_diff", "fomc_doc_hawkish"]
OLS_Y_COL = "sp500_ret"

def run_ols(data, label):
    """OLS Spec A with HAC(5) on a given DataFrame. Returns result dict."""
    needed = [OLS_Y_COL] + OLS_COLS
    d = data[needed].dropna()
    Y = d[OLS_Y_COL]
    X = sm.add_constant(d[OLS_COLS])
    res = sm.OLS(Y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {
        "label"          : label,
        "N"              : int(res.nobs),
        "sm_coef"        : res.params.get("sent_mean",    np.nan),
        "sm_pval"        : res.pvalues.get("sent_mean",   np.nan),
        "snr_coef"       : res.params.get("sent_neg_ratio", np.nan),
        "snr_pval"       : res.pvalues.get("sent_neg_ratio", np.nan),
        "vix_coef"       : res.params.get("vix_change",   np.nan),
        "vix_pval"       : res.pvalues.get("vix_change",  np.nan),
        "r2"             : res.rsquared,
    }


VAR_COLS = ["sent_mean", "vix_change", "sp500_ret", "colcap_ret"]

def run_var(data, label, lag=1):
    """Quadrivariate VAR(1) on a given DataFrame. Returns result dict."""
    needed = VAR_COLS
    d = data[needed].dropna()
    if len(d) < 30:
        return {"label": label, "N": len(d), "stable": False,
                "gc_sp_co_p": np.nan, "gc_sm_co_p": np.nan,
                "fevd_sent_h5": np.nan, "fevd_sp_h5": np.nan}

    res = VAR(d).fit(lag, trend="c")
    stable = res.is_stable()

    # Granger causality
    try:
        gc_sp_co_p = res.test_causality("colcap_ret", ["sp500_ret"], kind="wald").pvalue
    except Exception:
        gc_sp_co_p = np.nan
    try:
        gc_sm_co_p = res.test_causality("colcap_ret", ["sent_mean"], kind="wald").pvalue
    except Exception:
        gc_sm_co_p = np.nan

    # FEVD at h=5
    # fevd.decomp shape: (K, h+1, K) — axis0=responding_eq, axis1=horizon, axis2=shock
    try:
        import io, contextlib
        _buf = io.StringIO()
        with contextlib.redirect_stdout(_buf):
            fevd = res.fevd(5)
        col_idx = VAR_COLS.index("colcap_ret")
        sm_idx  = VAR_COLS.index("sent_mean")
        sp_idx  = VAR_COLS.index("sp500_ret")
        # h=5 means index 4 on axis 1 (0-indexed: 0,1,2,3,4)
        fevd_sent_h5 = fevd.decomp[col_idx, 4, sm_idx] * 100
        fevd_sp_h5   = fevd.decomp[col_idx, 4, sp_idx]  * 100
    except Exception as e2:
        fevd_sent_h5 = np.nan
        fevd_sp_h5   = np.nan

    return {
        "label"        : label,
        "N"            : len(d),
        "stable"       : stable,
        "gc_sp_co_p"   : gc_sp_co_p,
        "gc_sm_co_p"   : gc_sm_co_p,
        "fevd_sent_h5" : fevd_sent_h5,
        "fevd_sp_h5"   : fevd_sp_h5,
    }


GARCH_Y_COL  = "sp500_ret"
GARCH_X_COLS = ["sent_mean"]   # Spec A

def run_garchx(data, label):
    """GARCH(1,1)-X with sent_mean in variance equation. Custom MLE."""
    d = data[[GARCH_Y_COL, "sent_mean"]].dropna()
    e     = d[GARCH_Y_COL].values
    x_arr = d[["sent_mean"]].values   # (T, 1)
    T     = len(e)

    if T < 50:
        return {"label": label, "N": T, "gamma_sent": np.nan,
                "gamma_p": np.nan, "alpha_beta": np.nan}

    n_x = x_arr.shape[1]

    def neg_ll(params):
        omega, alpha, beta = params[0], params[1], params[2]
        gammas = params[3:3 + n_x]
        if omega <= 1e-8 or alpha < 0 or beta < 0: return 1e10
        if alpha + beta >= 1.0 - 1e-8:             return 1e10
        h = np.empty(T)
        h[0] = np.var(e)
        for t in range(1, T):
            h[t] = (omega + alpha * e[t-1]**2 + beta * h[t-1]
                    + np.dot(gammas, x_arr[t]))
            if h[t] <= 1e-10: return 1e10
        ll = -0.5 * np.sum(np.log(2 * np.pi * h) + e**2 / h)
        return -ll

    p0 = np.array([1e-5, 0.08, 0.88] + [0.0] * n_x)
    bounds = [(1e-9, None), (0, 0.999), (0, 0.999)] + [(-10, 10)] * n_x

    res_opt = optimize.minimize(neg_ll, p0, method="L-BFGS-B", bounds=bounds,
                                options={"maxiter": 2000, "ftol": 1e-12})
    if not res_opt.success:
        # retry with tighter start
        p0b = np.array([1e-5, 0.05, 0.90] + [0.0] * n_x)
        res_opt = optimize.minimize(neg_ll, p0b, method="L-BFGS-B", bounds=bounds,
                                    options={"maxiter": 5000, "ftol": 1e-14})

    params_hat = res_opt.x
    alpha_hat  = params_hat[1]
    beta_hat   = params_hat[2]
    gamma_hat  = params_hat[3]   # sent_mean coefficient

    # Numerical Hessian for SE
    try:
        eps = 1e-5 * np.maximum(np.abs(params_hat), 1e-4)
        n_par = len(params_hat)
        H = np.zeros((n_par, n_par))
        f0 = neg_ll(params_hat)
        for i in range(n_par):
            for j in range(i, n_par):
                ei = np.zeros(n_par); ei[i] = eps[i]
                ej = np.zeros(n_par); ej[j] = eps[j]
                if i == j:
                    fpp = neg_ll(params_hat + ei)
                    fmm = neg_ll(params_hat - ei)
                    H[i, i] = (fpp - 2 * f0 + fmm) / eps[i]**2
                else:
                    fpp = neg_ll(params_hat + ei + ej)
                    fpm = neg_ll(params_hat + ei - ej)
                    fmp = neg_ll(params_hat - ei + ej)
                    fmm = neg_ll(params_hat - ei - ej)
                    H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * eps[i] * eps[j])
        cov = np.linalg.inv(H)
        se = np.sqrt(np.abs(np.diag(cov)))
        gamma_se = se[3]
        gamma_t  = gamma_hat / gamma_se if gamma_se > 0 else np.nan
        gamma_p  = 2 * (1 - stats.t.cdf(abs(gamma_t), df=max(T - n_par, 1)))
    except Exception:
        gamma_p = np.nan

    return {
        "label"      : label,
        "N"          : T,
        "gamma_sent" : gamma_hat,
        "gamma_p"    : gamma_p,
        "alpha_beta" : alpha_hat + beta_hat,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — OLS ROBUSTNESS BY SUBSAMPLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 2 — OLS ROBUSTNESS BY SUBSAMPLE")
print("=" * 76)

ols_results = {}
for label, data in [("Full sample", df), ("Crisis", df_crisis), ("Tranquil", df_tranquil)]:
    r = run_ols(data, label)
    ols_results[label] = r

def sig_star(p):
    if np.isnan(p): return ""
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

header = f"  {'Metric':<28} {'Full sample':>14} {'Crisis':>12} {'Tranquil':>12}"
print("\n" + header)
print("  " + "─" * 70)

rows = [
    ("N obs",         "N",       "d",   False),
    ("sent_mean coef","sm_coef", ".5f", True),
    ("sent_mean p",   "sm_pval", ".4f", True),
    ("sent_neg_ratio coef","snr_coef",".5f", True),
    ("sent_neg_ratio p",  "snr_pval",".4f", True),
    ("vix_change coef",   "vix_coef",".5f", True),
    ("vix_change p",      "vix_pval",".4f", True),
    ("R²",            "r2",      ".4f", False),
]
for display, key, fmt, has_star in rows:
    vals = []
    for lbl in ["Full sample", "Crisis", "Tranquil"]:
        v = ols_results[lbl].get(key, np.nan)
        if fmt == "d":
            vals.append(f"{int(v):>6d}")
        elif not np.isnan(v):
            star = sig_star(ols_results[lbl].get(key.replace("coef","pval").replace("_pval","_pval"), np.nan)) if has_star and "coef" in key else (sig_star(v) if has_star and "pval" in key else "")
            vals.append(f"{v:{fmt}}{star}")
        else:
            vals.append("  n/a")
    print(f"  {display:<28} {vals[0]:>14} {vals[1]:>12} {vals[2]:>12}")

print("\n  Key question: Are sentiment coefficients larger in crisis?")
sm_full = ols_results["Full sample"]["sm_coef"]
sm_cris = ols_results["Crisis"]["sm_coef"]
sm_tran = ols_results["Tranquil"]["sm_coef"]
print(f"  sent_mean: full={sm_full:.5f}  crisis={sm_cris:.5f}  tranquil={sm_tran:.5f}")
if sm_cris < sm_tran:
    print("  → YES: sent_mean more negative in crisis periods (stronger transmission)")
else:
    print("  → NO: sent_mean is NOT more negative in crisis periods")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — VAR ROBUSTNESS BY SUBSAMPLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 3 — VAR ROBUSTNESS BY SUBSAMPLE")
print("=" * 76)

var_results = {}
for label, data in [("Full sample", df), ("Crisis", df_crisis), ("Tranquil", df_tranquil)]:
    print(f"\n  Estimating VAR(1) [{label}] ...")
    r = run_var(data, label, lag=1)
    var_results[label] = r
    if "error" in r:
        print(f"    WARNING: {r['error']}")
    print(f"    N={r['N']}  stable={r.get('stable','?')}")
    print(f"    Granger sp500→colcap : p={r['gc_sp_co_p']:.4f}{sig_star(r['gc_sp_co_p'])}")
    print(f"    Granger sent_mean→colcap: p={r['gc_sm_co_p']:.4f}{sig_star(r['gc_sm_co_p'])}")
    print(f"    FEVD colcap ← sent_mean  h=5: {r['fevd_sent_h5']:.2f}%")
    print(f"    FEVD colcap ← sp500_ret  h=5: {r['fevd_sp_h5']:.2f}%")

print("\n  Key question: Is transmission stronger in crisis?")
for metric, key in [("GC sp500→CO p", "gc_sp_co_p"), ("FEVD sent h=5", "fevd_sent_h5"), ("FEVD sp500 h=5", "fevd_sp_h5")]:
    fc = var_results["Full sample"].get(key, np.nan)
    cr = var_results["Crisis"].get(key, np.nan)
    tr = var_results["Tranquil"].get(key, np.nan)
    print(f"  {metric:<22}: full={fc:.4f}  crisis={cr:.4f}  tranquil={tr:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4 — GARCH ROBUSTNESS BY SUBSAMPLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 4 — GARCH-X ROBUSTNESS BY SUBSAMPLE")
print("=" * 76)

garch_results = {}
for label, data in [("Full sample", df), ("Crisis", df_crisis), ("Tranquil", df_tranquil)]:
    print(f"\n  Estimating GARCH(1,1)-X [{label}] ...")
    r = run_garchx(data, label)
    garch_results[label] = r
    print(f"    N={r['N']}")
    print(f"    γ_sent_mean = {r['gamma_sent']:.6f}  p={r['gamma_p']:.4f}{sig_star(r['gamma_p'])}")
    print(f"    α+β (persistence) = {r['alpha_beta']:.4f}")

print("\n  Key question: Is sentiment-volatility link stronger in crisis?")
gc_full = garch_results["Full sample"]["gamma_sent"]
gc_cris = garch_results["Crisis"]["gamma_sent"]
gc_tran = garch_results["Tranquil"]["gamma_sent"]
print(f"  γ_sent: full={gc_full:.6f}  crisis={gc_cris:.6f}  tranquil={gc_tran:.6f}")
if abs(gc_cris) > abs(gc_tran):
    print("  → YES: |γ_sent| larger in crisis periods (stronger volatility amplification)")
else:
    print("  → NO: |γ_sent| is NOT larger in crisis periods")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 5 — SUMMARY COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 5 — SUMMARY COMPARISON TABLE")
print("=" * 76)

summary_rows = [
    ("OLS: sent_mean coef",    ols_results,   "sm_coef",       ".5f"),
    ("OLS: sent_mean p",       ols_results,   "sm_pval",       ".4f"),
    ("OLS: R²",                ols_results,   "r2",            ".4f"),
    ("VAR: GC sp500→CO p",     var_results,   "gc_sp_co_p",    ".4f"),
    ("VAR: GC sent→CO p",      var_results,   "gc_sm_co_p",    ".4f"),
    ("VAR: FEVD sent h=5 (%)", var_results,   "fevd_sent_h5",  ".2f"),
    ("VAR: FEVD sp500 h=5 (%)",var_results,   "fevd_sp_h5",    ".2f"),
    ("GARCH: γ_sent",          garch_results, "gamma_sent",    ".6f"),
    ("GARCH: γ_sent p",        garch_results, "gamma_p",       ".4f"),
    ("GARCH: α+β persist",     garch_results, "alpha_beta",    ".4f"),
]

hdr = f"\n  {'Metric':<30} {'Full sample':>14} {'Crisis':>12} {'Tranquil':>12}"
print(hdr)
print("  " + "─" * 72)

csv_rows = []
for display, src_dict, key, fmt in summary_rows:
    vals = []
    csv_row = {"Metric": display}
    for lbl in ["Full sample", "Crisis", "Tranquil"]:
        v = src_dict[lbl].get(key, np.nan)
        if np.isnan(v):
            formatted = "  n/a"
        else:
            formatted = f"{v:{fmt}}"
        # Add significance stars for p-values
        if "p" in key and not np.isnan(v):
            formatted += sig_star(v)
        vals.append(formatted)
        csv_row[lbl] = f"{v:{fmt}}" if not np.isnan(v) else "n/a"
    print(f"  {display:<30} {vals[0]:>14} {vals[1]:>12} {vals[2]:>12}")
    csv_rows.append(csv_row)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 6 — SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 6 — SAVING OUTPUTS")
print("=" * 76)

# Build report text
report_lines = []
report_lines.append("=" * 76)
report_lines.append("STEP 6.1 — SUB-SAMPLE ROBUSTNESS ANALYSIS")
report_lines.append("Thesis: US Financial Narrative Transmission to Colombian Markets")
report_lines.append("=" * 76)

report_lines.append("\n━━━ SUBSAMPLE DEFINITIONS ━━━")
for name, start, end in crisis_windows:
    report_lines.append(f"  {name:10s}: {start} → {end}")
report_lines.append(f"\n  Total N={N_total}  |  Crisis N={N_crisis} ({100*N_crisis/N_total:.1f}%)  |  Tranquil N={N_tranquil} ({100*N_tranquil/N_total:.1f}%)")

report_lines.append("\n━━━ OLS RESULTS ━━━")
for lbl in ["Full sample", "Crisis", "Tranquil"]:
    r = ols_results[lbl]
    report_lines.append(f"\n  [{lbl}]  N={r['N']}")
    report_lines.append(f"    sent_mean      : coef={r['sm_coef']:+.5f}  p={r['sm_pval']:.4f}{sig_star(r['sm_pval'])}")
    report_lines.append(f"    sent_neg_ratio : coef={r['snr_coef']:+.5f}  p={r['snr_pval']:.4f}{sig_star(r['snr_pval'])}")
    report_lines.append(f"    vix_change     : coef={r['vix_coef']:+.5f}  p={r['vix_pval']:.4f}{sig_star(r['vix_pval'])}")
    report_lines.append(f"    R²             : {r['r2']:.4f}")

report_lines.append("\n━━━ VAR RESULTS ━━━")
for lbl in ["Full sample", "Crisis", "Tranquil"]:
    r = var_results[lbl]
    report_lines.append(f"\n  [{lbl}]  N={r['N']}  stable={r.get('stable','?')}")
    report_lines.append(f"    Granger sp500→colcap : p={r['gc_sp_co_p']:.4f}{sig_star(r['gc_sp_co_p'])}")
    report_lines.append(f"    Granger sent→colcap  : p={r['gc_sm_co_p']:.4f}{sig_star(r['gc_sm_co_p'])}")
    report_lines.append(f"    FEVD colcap←sent h=5 : {r['fevd_sent_h5']:.2f}%")
    report_lines.append(f"    FEVD colcap←sp500 h=5: {r['fevd_sp_h5']:.2f}%")

report_lines.append("\n━━━ GARCH-X RESULTS ━━━")
for lbl in ["Full sample", "Crisis", "Tranquil"]:
    r = garch_results[lbl]
    report_lines.append(f"\n  [{lbl}]  N={r['N']}")
    report_lines.append(f"    γ_sent_mean = {r['gamma_sent']:.6f}  p={r['gamma_p']:.4f}{sig_star(r['gamma_p'])}")
    report_lines.append(f"    α+β (persistence) = {r['alpha_beta']:.4f}")

report_lines.append("\n━━━ SUMMARY TABLE ━━━")
report_lines.append(f"  {'Metric':<30} {'Full sample':>14} {'Crisis':>12} {'Tranquil':>12}")
report_lines.append("  " + "─" * 72)
for display, src_dict, key, fmt in summary_rows:
    vals = []
    for lbl in ["Full sample", "Crisis", "Tranquil"]:
        v = src_dict[lbl].get(key, np.nan)
        formatted = f"{v:{fmt}}" if not np.isnan(v) else "  n/a"
        if "p" in key and not np.isnan(v):
            formatted += sig_star(v)
        vals.append(formatted)
    report_lines.append(f"  {display:<30} {vals[0]:>14} {vals[1]:>12} {vals[2]:>12}")

report_lines.append("\n━━━ INTERPRETATION ━━━")
report_lines.append(f"  OLS sent_mean: full={sm_full:.5f}  crisis={sm_cris:.5f}  tranquil={sm_tran:.5f}")
if sm_cris < sm_tran:
    report_lines.append("  → Sentiment effect on SP500 is MORE negative in crisis periods: supports asymmetric transmission hypothesis.")
else:
    report_lines.append("  → Sentiment effect is not uniformly stronger in crisis — may reflect mean-reversion or relief-rally dynamics.")
report_lines.append(f"  GARCH γ_sent: full={gc_full:.6f}  crisis={gc_cris:.6f}  tranquil={gc_tran:.6f}")
if abs(gc_cris) > abs(gc_tran):
    report_lines.append("  → Sentiment amplifies SP500 conditional volatility more strongly in crisis periods.")
else:
    report_lines.append("  → Sentiment-volatility link is not clearly stronger in crisis subsamples.")
report_lines.append("\n  Note: VAR Granger and FEVD results reveal whether the dynamic propagation")
report_lines.append("  from US sentiment → SP500 → ColCap intensifies under market stress.")

report_text = "\n".join(report_lines)

# Save report
with open("step_6_1_subsample_report.txt", "w") as f:
    f.write(report_text)
print(f"  → step_6_1_subsample_report.txt")

# Save CSV
csv_df = pd.DataFrame(csv_rows)
csv_df.to_csv("subsample_comparison.csv", index=False)
print(f"  → subsample_comparison.csv")

print("\n" + "=" * 76)
print("STEP 6.1 COMPLETE")
print("=" * 76)
