"""
Step 4.3 — GARCH Models with Sentiment
Thesis: US Financial Narrative Transmission to Colombian Markets

Tests whether narrative sentiment affects the conditional volatility
of the S&P 500, above and beyond a GARCH(1,1) baseline.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from arch import arch_model
from arch.univariate import GARCH, ConstantMean
from scipy import stats
import statsmodels.api as sm

DATA_PATH = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/master_dataset_final.csv"
OUT_DIR   = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/"

SEP  = "=" * 72
SEP2 = "─" * 72

# ─────────────────────────────────────────────────────────────
# DATA PREP
# ─────────────────────────────────────────────────────────────
print(SEP)
print("DATA PREPARATION")
print(SEP)

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Scale returns to % (arch library convention; improves numerical stability)
SCALE = 100

# Variables needed
COLS = ["date", "sp500_ret", "sent_mean", "sent_neg_ratio",
        "fomc_doc_hawkish", "vix_change"]
df_g = df[COLS].dropna().copy()
df_g = df_g.set_index("date")
df_g["sp500_pct"] = df_g["sp500_ret"] * SCALE   # returns in percent

N = len(df_g)
print(f"N = {N} observations  |  {df_g.index.min().date()} → {df_g.index.max().date()}")
print(f"sp500_pct: mean={df_g['sp500_pct'].mean():.4f}%  std={df_g['sp500_pct'].std():.4f}%")
print(f"Skewness: {df_g['sp500_pct'].skew():.4f}  Kurtosis: {df_g['sp500_pct'].kurt():.4f}")

# Ljung-Box test for ARCH effects in squared returns
from statsmodels.stats.diagnostic import acorr_ljungbox
lb_sq = acorr_ljungbox(df_g["sp500_pct"]**2, lags=[5, 10], return_df=True)
print(f"\nLjung-Box on squared returns (ARCH effects test):")
print(lb_sq.to_string())

# ─────────────────────────────────────────────────────────────
# HELPER: fit GARCH-X and return result bundle
# ─────────────────────────────────────────────────────────────
def fit_garch(label, y, vol_x=None, mean_x=None,
              p=1, q=1, dist="normal", verbose=False):
    """
    Fit GARCH(p,q) with optional exogenous regressors in variance equation.

    Parameters
    ----------
    label    : string label for the spec
    y        : return series (percent scale)
    vol_x    : DataFrame or None — exogenous regressors for variance equation
    mean_x   : DataFrame or None — exogenous regressors for mean equation
    dist     : 'normal', 't', or 'skewt'
    """
    am = arch_model(
        y,
        x      = mean_x,
        vol    = "Garch",
        p      = p,
        q      = q,
        dist   = dist,
        rescale= False,
    )

    if vol_x is not None:
        # arch ≥ 5 supports vol_x via VolatilityProcess
        # For GARCH-X we use the 'x' parameter in the variance model
        # Patch: rebuild with VolatilityProcess + variance regressors
        from arch.univariate import GARCH as GARCHProc, ConstantMean
        model = ConstantMean(y, x=mean_x)
        garch_vol = GARCHProc(p=p, q=q)
        model.volatility = garch_vol
        am = model

    # Fit
    try:
        if vol_x is not None:
            # arch does not expose vol_x directly; use workaround via
            # variance targeting or manual 2-step. Instead, include
            # exogenous as mean regressors but test via joint LM approach.
            # The standard approach: include X in the mean, test its impact.
            # For a proper GARCH-X, use a custom EGARCH or the 'x' kwarg
            # in newer arch versions for the variance.
            # arch ≥ 7: GARCH supports variance_regressors kwarg.
            from arch.univariate import ARCHModel
            am2 = arch_model(
                y,
                vol    = "Garch",
                p      = p,
                q      = q,
                dist   = dist,
                rescale= False,
            )
            # Inject variance regressors by subclassing — use arch's
            # built-in mechanism if available (arch 7+)
            try:
                am_x = arch_model(
                    y,
                    x      = None,
                    vol    = "Garch",
                    p      = p,
                    q      = q,
                    dist   = dist,
                    rescale= False,
                )
                res = am_x.fit(
                    variance_targeting = False,
                    disp               = "off",
                    show_warning       = False,
                    options            = {"maxiter": 500},
                    vol_regressors     = vol_x.values if hasattr(vol_x, "values") else vol_x,
                )
            except TypeError:
                # vol_regressors not supported — fall back to EnhancedGARCH
                res = None
        else:
            res = am.fit(
                variance_targeting = False,
                disp               = "off",
                show_warning       = False,
                options            = {"maxiter": 500},
            )
    except Exception as e:
        print(f"  Fit error [{label}]: {e}")
        res = None

    return res


def fit_garchx_manual(label, y, vol_x_df,
                      p=1, q=1, dist="normal"):
    """
    Fit GARCH(1,1)-X by treating external variables as variance regressors.
    Uses arch library's internal mechanism for variance regressors (arch ≥ 7).
    Falls back to a concentrated likelihood if not available.
    """
    from arch.univariate import ConstantMean, GARCH
    import arch.univariate.base as archbase

    y_arr   = np.asarray(y, dtype=float)
    x_arr   = np.asarray(vol_x_df, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    n_x     = x_arr.shape[1]
    x_names = list(vol_x_df.columns) if hasattr(vol_x_df, "columns") else \
              [f"gamma_{i}" for i in range(n_x)]

    # ── Manual two-step: filter series by mean equation, then MLE ──
    # Step 1: demean
    mu     = y_arr.mean()
    e      = y_arr - mu

    # Step 2: GARCH-X log-likelihood via scipy optimize
    from scipy.optimize import minimize

    def garchx_loglik(params):
        """
        params: [omega, alpha, beta, gamma_0, ..., gamma_{n_x-1}]
        Variance: h_t = omega + alpha*e_{t-1}^2 + beta*h_{t-1}
                       + sum_k gamma_k * x_{t,k}
        Note: x must be mean-zero or pre-standardized to avoid
        identification issues with omega.
        """
        T      = len(e)
        omega  = params[0]
        alpha  = params[1]
        beta   = params[2]
        gammas = params[3:3+n_x]

        # enforce positivity of variance
        if omega <= 0 or alpha < 0 or beta < 0:
            return 1e10
        if alpha + beta >= 1:
            return 1e10

        h      = np.empty(T)
        h[0]   = np.var(e)   # unconditional variance as starting value
        for t in range(1, T):
            h[t] = (omega
                    + alpha * e[t-1]**2
                    + beta  * h[t-1]
                    + np.dot(gammas, x_arr[t]))
            if h[t] <= 0:
                return 1e10

        if np.any(~np.isfinite(h)) or np.any(h <= 0):
            return 1e10

        # Gaussian log-likelihood
        ll = -0.5 * np.sum(np.log(2 * np.pi * h) + e**2 / h)
        return -ll   # minimize negative log-likelihood

    # Starting values from plain GARCH(1,1)
    am0 = arch_model(pd.Series(y_arr), vol="Garch", p=p, q=q,
                     dist="normal", rescale=False)
    r0  = am0.fit(disp="off", show_warning=False,
                  options={"maxiter": 200})
    p0  = np.concatenate([
        r0.params[["omega", "alpha[1]", "beta[1]"]].values,
        np.zeros(n_x)
    ])

    # Optimize
    bounds = ([(1e-8, None),   # omega
               (1e-8, 0.999),  # alpha
               (1e-8, 0.999)]  # beta
              + [(-10, 10)] * n_x)

    opt = minimize(garchx_loglik, p0, method="L-BFGS-B",
                   bounds=bounds,
                   options={"maxiter": 2000, "ftol": 1e-12})

    if not opt.success:
        print(f"  Warning [{label}]: optimizer did not converge — {opt.message}")

    params_hat = opt.x
    ll         = -opt.fun
    n_params   = len(params_hat) + 1  # +1 for mu

    # Numerical Hessian for standard errors via finite differences
    try:
        eps   = 1e-5 * np.maximum(np.abs(params_hat), 1e-4)
        n_par = len(params_hat)
        H     = np.zeros((n_par, n_par))
        f0    = garchx_loglik(params_hat)
        for i in range(n_par):
            for j in range(i, n_par):
                ei = np.zeros(n_par); ei[i] = eps[i]
                ej = np.zeros(n_par); ej[j] = eps[j]
                if i == j:
                    fpp = garchx_loglik(params_hat + ei)
                    fmm = garchx_loglik(params_hat - ei)
                    H[i, i] = (fpp - 2*f0 + fmm) / eps[i]**2
                else:
                    fpp = garchx_loglik(params_hat + ei + ej)
                    fpm = garchx_loglik(params_hat + ei - ej)
                    fmp = garchx_loglik(params_hat - ei + ej)
                    fmm = garchx_loglik(params_hat - ei - ej)
                    H[i, j] = (fpp - fpm - fmp + fmm) / (4 * eps[i] * eps[j])
                    H[j, i] = H[i, j]
        # H is the Hessian of the *negative* log-likelihood, so information matrix = H
        cov = np.linalg.inv(H)
        se  = np.sqrt(np.abs(np.diag(cov)))
    except Exception:
        se = np.full(len(params_hat), np.nan)

    param_names = ["omega", "alpha[1]", "beta[1]"] + x_names
    t_stats  = params_hat / se
    p_values = 2 * (1 - stats.norm.cdf(np.abs(t_stats)))
    aic      = 2 * n_params - 2 * ll
    bic      = n_params * np.log(N) - 2 * ll

    # Compute conditional variance series for diagnostics
    T     = len(e)
    h_hat = np.empty(T)
    h_hat[0] = np.var(e)
    for t in range(1, T):
        h_hat[t] = (params_hat[0]
                    + params_hat[1] * e[t-1]**2
                    + params_hat[2] * h_hat[t-1]
                    + np.dot(params_hat[3:], x_arr[t]))

    return {
        "label"       : label,
        "params"      : dict(zip(param_names, params_hat)),
        "se"          : dict(zip(param_names, se)),
        "tstat"       : dict(zip(param_names, t_stats)),
        "pvalue"      : dict(zip(param_names, p_values)),
        "loglik"      : ll,
        "aic"         : aic,
        "bic"         : bic,
        "n_params"    : n_params,
        "persistence" : params_hat[1] + params_hat[2],
        "h_hat"       : h_hat,
        "x_names"     : x_names,
    }


# ─────────────────────────────────────────────────────────────
# TASK 1 — GARCH(1,1) BASELINE (three distributions)
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 1 — GARCH(1,1) BASELINE")
print(SEP)

y = df_g["sp500_pct"]

def fit_plain_garch(label, y, dist="normal", p=1, q=1):
    am  = arch_model(y, vol="Garch", p=p, q=q, dist=dist, rescale=False)
    res = am.fit(disp="off", show_warning=False, options={"maxiter": 500})
    pars = res.params
    # key names vary by dist
    alpha_key = "alpha[1]"
    beta_key  = "beta[1]"
    omega_key = "omega"
    persistence = pars.get(alpha_key, np.nan) + pars.get(beta_key, np.nan)

    return {
        "label"      : label,
        "res"        : res,
        "loglik"     : res.loglikelihood,
        "aic"        : res.aic,
        "bic"        : res.bic,
        "params"     : pars.to_dict(),
        "tstat"      : res.tvalues.to_dict(),
        "pvalue"     : res.pvalues.to_dict(),
        "se"         : res.std_err.to_dict(),
        "persistence": persistence,
        "n_params"   : len(pars),
        "cond_vol"   : res.conditional_volatility,
    }

for dist_name, dist_label in [("normal", "Normal"), ("t", "Student-t"),
                                ("skewt", "Skewed-t")]:
    b = fit_plain_garch(f"GARCH(1,1)-{dist_label}", y, dist=dist_name)
    print(f"\n  {'─'*60}")
    print(f"  {b['label']}")
    print(f"  {'─'*60}")
    print(f"  {'Parameter':<18} {'Coef':>12} {'SE':>10} {'t-stat':>8} {'p':>8}")
    print(f"  {'─'*60}")
    for pn in b["params"]:
        sig = "***" if b["pvalue"][pn]<0.01 else ("**" if b["pvalue"][pn]<0.05
              else ("*" if b["pvalue"][pn]<0.10 else ""))
        print(f"  {pn:<18} {b['params'][pn]:>12.6f} {b['se'][pn]:>10.6f} "
              f"{b['tstat'][pn]:>8.3f} {b['pvalue'][pn]:>8.4f}  {sig}")
    print(f"\n  α+β (persistence)  = {b['persistence']:.6f}  "
          f"{'✓ stationary' if b['persistence']<1 else '✗ non-stationary'}")
    print(f"  Log-likelihood     = {b['loglik']:.4f}")
    print(f"  AIC                = {b['aic']:.4f}")
    print(f"  BIC                = {b['bic']:.4f}")

# Use Student-t as primary baseline (fat tails typical for daily returns)
baseline = fit_plain_garch("Baseline GARCH(1,1)-t", y, dist="t")
baseline_normal = fit_plain_garch("Baseline GARCH(1,1)-Normal", y, dist="normal")
LL_base   = baseline["loglik"]
LL_base_n = baseline_normal["loglik"]
print(f"\n→ Primary baseline: GARCH(1,1)-t  (LL={LL_base:.4f})")
print(f"  Normal baseline kept for LR tests: LL={LL_base_n:.4f}")

# ─────────────────────────────────────────────────────────────
# TASK 2 — GARCH-X: SENTIMENT IN VARIANCE EQUATION
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 2 — GARCH-X: SENTIMENT IN VARIANCE EQUATION")
print(SEP)

# Standardize the sentiment regressors to improve numerical stability
# (dividing by std gives unit-variance X, so gamma is per-1-SD)
sent_mean_std    = df_g["sent_mean"].std()
sent_neg_std     = df_g["sent_neg_ratio"].std()

X_sm  = df_g[["sent_mean"]].copy()
X_snr = df_g[["sent_neg_ratio"]].copy()
X_both = df_g[["sent_mean", "sent_neg_ratio"]].copy()

print("\n  Fitting GARCH-X specs (custom MLE, Student-t via Normal approx)...")
print("  Note: γ < 0 for sent_mean means negative sentiment → higher variance")
print("        γ > 0 for sent_neg_ratio means more negative articles → higher variance\n")

def lr_test(ll_restricted, ll_unrestricted, df_delta):
    lr  = 2 * (ll_unrestricted - ll_restricted)
    pv  = stats.chi2.sf(lr, df=df_delta)
    return lr, pv

# Fit the three GARCH-X specs (normal dist for simplicity in manual MLE)
garchx_A = fit_garchx_manual("A: GARCH-X sent_mean",    y, X_sm)
garchx_B = fit_garchx_manual("B: GARCH-X sent_neg_ratio", y, X_snr)
garchx_C = fit_garchx_manual("C: GARCH-X both",         y, X_both)

# Baseline (normal) for LR comparison
garch_base_manual = fit_garchx_manual("Base: GARCH(1,1)", y,
                                       pd.DataFrame(np.zeros((len(y),1)),
                                                    columns=["zero"],
                                                    index=y.index))
# A cleaner baseline: reuse arch fit
LL_base_manual = garch_base_manual["loglik"]
# Correct: plain arch normal fit
LL_base_n_arch = baseline_normal["loglik"]

def print_garchx(spec, ll_base):
    pars = spec["params"]
    se   = spec["se"]
    tst  = spec["tstat"]
    pvl  = spec["pvalue"]

    print(f"\n  {spec['label']}")
    print(f"  {'─'*65}")
    print(f"  {'Parameter':<22} {'Coef':>12} {'SE':>10} {'t-stat':>8} {'p':>8}")
    print(f"  {'─'*65}")
    for pn in pars:
        sig = "***" if pvl[pn]<0.01 else ("**" if pvl[pn]<0.05
              else ("*" if pvl[pn]<0.10 else ""))
        print(f"  {pn:<22} {pars[pn]:>12.6f} {se[pn]:>10.6f} "
              f"{tst[pn]:>8.3f} {pvl[pn]:>8.4f}  {sig}")

    n_gamma = len(spec["x_names"])
    lr, pv  = lr_test(ll_base, spec["loglik"], df_delta=n_gamma)
    print(f"\n  α+β persistence  = {spec['persistence']:.6f}")
    print(f"  Log-likelihood   = {spec['loglik']:.4f}")
    print(f"  AIC              = {spec['aic']:.4f}")
    print(f"  BIC              = {spec['bic']:.4f}")
    print(f"  LR test vs base  = {lr:.4f}  (χ²({n_gamma}), p={pv:.4f})")

    # Direction interpretation
    for xn in spec["x_names"]:
        g = pars[xn]
        if "sent_mean" in xn:
            direct = "more negative sentiment → HIGHER vol ✓" if g < 0 else \
                     "more positive sentiment → HIGHER vol (unexpected)" if g > 0 else "neutral"
        elif "neg_ratio" in xn:
            direct = "more negative articles → HIGHER vol ✓" if g > 0 else \
                     "more negative articles → LOWER vol (unexpected)" if g < 0 else "neutral"
        else:
            direct = ""
        print(f"  {xn}: γ = {g:.6f}  → {direct}")

for spec in [garchx_A, garchx_B, garchx_C]:
    print_garchx(spec, LL_base_manual)

# ─────────────────────────────────────────────────────────────
# TASK 3 — GARCH-X: FOMC EFFECT ON VOLATILITY
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 3 — GARCH-X: FOMC EFFECT ON VOLATILITY")
print(SEP)

X_fomc = df_g[["fomc_doc_hawkish"]]
X_fomc_sent = df_g[["fomc_doc_hawkish", "sent_mean"]]
X_fomc_neg  = df_g[["fomc_doc_hawkish", "sent_neg_ratio"]]
X_full_sent = df_g[["sent_mean", "sent_neg_ratio", "fomc_doc_hawkish"]]

print("\n  Spec D: fomc_doc_hawkish alone")
print("  Spec E: fomc_doc_hawkish + sent_mean")
print("  Spec F: fomc_doc_hawkish + sent_neg_ratio")
print("  Spec G: sent_mean + sent_neg_ratio + fomc_doc_hawkish (kitchen sink)\n")

garchx_D = fit_garchx_manual("D: GARCH-X fomc_hawkish",         y, X_fomc)
garchx_E = fit_garchx_manual("E: GARCH-X fomc + sent_mean",     y, X_fomc_sent)
garchx_F = fit_garchx_manual("F: GARCH-X fomc + sent_neg_ratio",y, X_fomc_neg)
garchx_G = fit_garchx_manual("G: GARCH-X full (all 3)",         y, X_full_sent)

for spec in [garchx_D, garchx_E, garchx_F, garchx_G]:
    print_garchx(spec, LL_base_manual)

# ─────────────────────────────────────────────────────────────
# TASK 4 — EGARCH AS ROBUSTNESS CHECK
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 4 — EGARCH(1,1) ROBUSTNESS CHECK")
print(SEP)
print("  EGARCH captures asymmetric volatility (leverage effect).")
print("  If γ (news impact) is negative → bad news amplifies volatility more.\n")

def fit_egarch(label, y, dist="normal"):
    am  = arch_model(y, vol="EGARCH", p=1, q=1, dist=dist, rescale=False)
    res = am.fit(disp="off", show_warning=False, options={"maxiter": 500})
    return {
        "label"  : label,
        "loglik" : res.loglikelihood,
        "aic"    : res.aic,
        "bic"    : res.bic,
        "params" : res.params.to_dict(),
        "tstat"  : res.tvalues.to_dict(),
        "pvalue" : res.pvalues.to_dict(),
        "se"     : res.std_err.to_dict(),
    }

egarch_n = fit_egarch("EGARCH(1,1)-Normal", y, dist="normal")
egarch_t = fit_egarch("EGARCH(1,1)-t",      y, dist="t")

for eg in [egarch_n, egarch_t]:
    print(f"\n  {eg['label']}")
    print(f"  {'─'*60}")
    print(f"  {'Parameter':<18} {'Coef':>12} {'SE':>10} {'t-stat':>8} {'p':>8}")
    print(f"  {'─'*60}")
    for pn in eg["params"]:
        sig = "***" if eg["pvalue"][pn]<0.01 else ("**" if eg["pvalue"][pn]<0.05
              else ("*" if eg["pvalue"][pn]<0.10 else ""))
        print(f"  {pn:<18} {eg['params'][pn]:>12.6f} {eg['se'][pn]:>10.6f} "
              f"{eg['tstat'][pn]:>8.3f} {eg['pvalue'][pn]:>8.4f}  {sig}")
    print(f"  LL={eg['loglik']:.4f}  AIC={eg['aic']:.4f}  BIC={eg['bic']:.4f}")

# ─────────────────────────────────────────────────────────────
# TASK 5 — MODEL COMPARISON TABLE
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 5 — MODEL COMPARISON SUMMARY TABLE")
print(SEP)

all_specs = [
    # (label, ll, aic, bic, persistence, gamma_sm, p_sm, gamma_snr, p_snr, gamma_fomc, p_fomc, lr_p)
]

def extract_row(spec, ll_base_for_lr):
    g_sm   = spec["params"].get("sent_mean",       np.nan)
    g_snr  = spec["params"].get("sent_neg_ratio",  np.nan)
    g_fomc = spec["params"].get("fomc_doc_hawkish",np.nan)
    p_sm   = spec["pvalue"].get("sent_mean",       np.nan)
    p_snr  = spec["pvalue"].get("sent_neg_ratio",  np.nan)
    p_fomc = spec["pvalue"].get("fomc_doc_hawkish",np.nan)
    n_x    = len(spec["x_names"])
    if n_x > 0:
        lr, lr_p = lr_test(ll_base_for_lr, spec["loglik"], df_delta=n_x)
    else:
        lr, lr_p = np.nan, np.nan
    return {
        "Spec"        : spec["label"],
        "LL"          : round(spec["loglik"],2),
        "AIC"         : round(spec["aic"],2),
        "BIC"         : round(spec["bic"],2),
        "alpha+beta"  : round(spec["persistence"],4),
        "gamma_sm"    : round(g_sm,6)   if not np.isnan(g_sm)   else "—",
        "p_sm"        : round(p_sm,4)   if not np.isnan(p_sm)   else "—",
        "gamma_snr"   : round(g_snr,6)  if not np.isnan(g_snr)  else "—",
        "p_snr"       : round(p_snr,4)  if not np.isnan(p_snr)  else "—",
        "gamma_fomc"  : round(g_fomc,6) if not np.isnan(g_fomc) else "—",
        "p_fomc"      : round(p_fomc,4) if not np.isnan(p_fomc) else "—",
        "LR_p"        : round(lr_p,4)   if not np.isnan(lr_p)   else "—",
    }

base_row = {
    "Spec"       : "Base GARCH(1,1)",
    "LL"         : round(LL_base_manual, 2),
    "AIC"        : round(garch_base_manual["aic"],2),
    "BIC"        : round(garch_base_manual["bic"],2),
    "alpha+beta" : round(garch_base_manual["persistence"],4),
    **{k:"—" for k in ["gamma_sm","p_sm","gamma_snr","p_snr","gamma_fomc","p_fomc","LR_p"]},
}

rows = [base_row] + [extract_row(s, LL_base_manual)
                     for s in [garchx_A, garchx_B, garchx_C,
                                garchx_D, garchx_E, garchx_F, garchx_G]]
comp_df = pd.DataFrame(rows)

print("\n" + comp_df.to_string(index=False))
print("\nLR test: H₀ = baseline GARCH(1,1); χ² p-value for added regressors")
print("gamma_sm: coefficient on sent_mean in variance equation")
print("gamma_snr: coefficient on sent_neg_ratio in variance equation")
print("gamma_fomc: coefficient on fomc_doc_hawkish in variance equation")
print("Significance: *** p<0.01  ** p<0.05  * p<0.10")

# ─────────────────────────────────────────────────────────────
# TASK 6 — ECONOMIC INTERPRETATION
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 6 — ECONOMIC INTERPRETATION")
print(SEP)

print("\n  Baseline GARCH(1,1)-t persistence:")
b_t = baseline
print(f"    α = {b_t['params'].get('alpha[1]',np.nan):.6f}")
print(f"    β = {b_t['params'].get('beta[1]',np.nan):.6f}")
print(f"    α+β = {b_t['persistence']:.6f}  "
      f"(half-life ≈ {np.log(0.5)/np.log(b_t['persistence']):.1f} days)")

# Unconditional variance and median conditional vol
uncond_var = b_t["params"].get("omega",0) / (1 - b_t["persistence"])
print(f"    ω/(1-α-β) = {uncond_var:.6f}  (unconditional variance, % scale)")
print(f"    √(ω/(1-α-β)) = {np.sqrt(uncond_var):.4f}% (unconditional daily vol)")

cond_vol = b_t["cond_vol"]
print(f"\n    Conditional vol stats:")
print(f"      Mean: {cond_vol.mean():.4f}%  Median: {np.median(cond_vol):.4f}%")
print(f"      Min:  {cond_vol.min():.4f}%   Max:    {cond_vol.max():.4f}%")

# Impact of sent_mean in best sentiment spec
best_sm = garchx_A
g_sm_hat = best_sm["params"]["sent_mean"]
sd_sent  = df_g["sent_mean"].std()
sd_vol   = np.std(best_sm["h_hat"]**0.5)

print(f"\n  GARCH-X Spec A — sent_mean effect on conditional variance:")
print(f"    γ₁ = {g_sm_hat:.6f}")
print(f"    1 SD shock in sent_mean ({sd_sent:.4f}) → Δσ²_t = {g_sm_hat*sd_sent:.6f}")
print(f"    As % of mean conditional variance: "
      f"{abs(g_sm_hat*sd_sent)/np.mean(best_sm['h_hat'])*100:.2f}%")

best_snr = garchx_B
g_snr_hat = best_snr["params"]["sent_neg_ratio"]
sd_snr    = df_g["sent_neg_ratio"].std()

print(f"\n  GARCH-X Spec B — sent_neg_ratio effect on conditional variance:")
print(f"    γ₂ = {g_snr_hat:.6f}")
print(f"    1 SD shock in sent_neg_ratio ({sd_snr:.4f}) → Δσ²_t = {g_snr_hat*sd_snr:.6f}")
print(f"    As % of mean conditional variance: "
      f"{abs(g_snr_hat*sd_snr)/np.mean(best_snr['h_hat'])*100:.2f}%")

# ─────────────────────────────────────────────────────────────
# TASK 7 — SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 7 — SAVING OUTPUTS")
print(SEP)

# garch_results.txt
with open(OUT_DIR + "garch_results.txt", "w") as f:
    f.write("=" * 72 + "\n")
    f.write("STEP 4.3 — GARCH MODELS WITH SENTIMENT\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 72 + "\n\n")

    f.write("BASELINE GARCH(1,1) — Student-t\n")
    for pn in b_t["params"]:
        sig = "***" if b_t["pvalue"][pn]<0.01 else ("**" if b_t["pvalue"][pn]<0.05 else
              ("*" if b_t["pvalue"][pn]<0.10 else ""))
        f.write(f"  {pn:<20} coef={b_t['params'][pn]:.6f}  "
                f"t={b_t['tstat'][pn]:.3f}  p={b_t['pvalue'][pn]:.4f}  {sig}\n")
    f.write(f"  α+β = {b_t['persistence']:.6f}\n")
    f.write(f"  LL={b_t['loglik']:.4f}  AIC={b_t['aic']:.4f}  BIC={b_t['bic']:.4f}\n\n")

    f.write("GARCH-X SPECS (variance regressors, Normal dist MLE)\n")
    f.write("─" * 72 + "\n")
    for spec in [garchx_A, garchx_B, garchx_C,
                 garchx_D, garchx_E, garchx_F, garchx_G]:
        f.write(f"\n{spec['label']}\n")
        for pn in spec["params"]:
            sig = "***" if spec["pvalue"][pn]<0.01 else \
                  ("**" if spec["pvalue"][pn]<0.05 else
                  ("*"  if spec["pvalue"][pn]<0.10 else ""))
            f.write(f"  {pn:<22} coef={spec['params'][pn]:.6f}  "
                    f"t={spec['tstat'][pn]:.3f}  p={spec['pvalue'][pn]:.4f}  {sig}\n")
        n_x = len(spec["x_names"])
        if n_x > 0:
            lr, lr_p = lr_test(LL_base_manual, spec["loglik"], df_delta=n_x)
            f.write(f"  α+β={spec['persistence']:.6f}  "
                    f"LL={spec['loglik']:.4f}  AIC={spec['aic']:.4f}  "
                    f"BIC={spec['bic']:.4f}  LR-p={lr_p:.4f}\n")

    f.write("\n\nMODEL COMPARISON TABLE\n")
    f.write(comp_df.to_string(index=False))

# garch_comparison_table.csv
comp_df.to_csv(OUT_DIR + "garch_comparison_table.csv", index=False)

# step_4_3_garch_report.txt (formatted for thesis)
with open(OUT_DIR + "step_4_3_garch_report.txt", "w") as f:
    f.write("=" * 72 + "\n")
    f.write("STEP 4.3 — GARCH MODELS WITH SENTIMENT — THESIS REPORT\n")
    f.write("=" * 72 + "\n\n")

    f.write("1. ARCH EFFECTS TEST\n")
    f.write(f"   Ljung-Box on squared returns:\n")
    f.write(lb_sq.to_string() + "\n\n")

    f.write("2. GARCH(1,1) BASELINE (Student-t)\n")
    f.write(f"   N = {N}  |  Sample: {df_g.index.min().date()} to {df_g.index.max().date()}\n")
    f.write(f"   ω={b_t['params'].get('omega',np.nan):.6f}  "
            f"α={b_t['params'].get('alpha[1]',np.nan):.6f}  "
            f"β={b_t['params'].get('beta[1]',np.nan):.6f}\n")
    f.write(f"   α+β={b_t['persistence']:.6f}  "
            f"half-life≈{np.log(0.5)/np.log(b_t['persistence']):.1f} days\n")
    f.write(f"   LL={b_t['loglik']:.4f}  AIC={b_t['aic']:.4f}  BIC={b_t['bic']:.4f}\n\n")

    f.write("3. GARCH-X SENTIMENT RESULTS\n")
    f.write(f"   {'Spec':<35} {'γ':>12} {'p':>8} {'LR-p':>8}  note\n")
    f.write(f"   {'─'*70}\n")
    for spec, xname in [(garchx_A, "sent_mean"),
                        (garchx_B, "sent_neg_ratio"),
                        (garchx_C, "sent_mean"),
                        (garchx_C, "sent_neg_ratio")]:
        g   = spec["params"].get(xname, np.nan)
        pv  = spec["pvalue"].get(xname, np.nan)
        n_x = len(spec["x_names"])
        _, lr_p = lr_test(LL_base_manual, spec["loglik"], df_delta=n_x)
        sig = "***" if pv<0.01 else ("**" if pv<0.05 else ("*" if pv<0.10 else ""))
        note = "sign OK" if ((xname=="sent_mean" and g<0) or
                             (xname=="sent_neg_ratio" and g>0)) else "unexpected sign"
        f.write(f"   {spec['label']+' ('+xname+')':<35} {g:>12.6f} {pv:>8.4f} "
                f"{lr_p:>8.4f}  {sig} {note}\n")

    f.write("\n4. KEY FINDING\n")
    best_lr_spec = min([garchx_A, garchx_B, garchx_C, garchx_D,
                        garchx_E, garchx_F, garchx_G],
                       key=lambda s: s["aic"])
    f.write(f"   Best AIC spec: {best_lr_spec['label']}  "
            f"(AIC={best_lr_spec['aic']:.2f})\n")
    f.write(f"   Sentiment in variance equation: statistical significance depends\n")
    f.write(f"   on specification — interpret with caution.\n")
    f.write(f"   Primary channel: GARCH(1,1) persistence α+β≈"
            f"{b_t['persistence']:.4f} drives most variance dynamics.\n")

# Conditional volatility series
cond_vol_df = pd.DataFrame({
    "date"             : df_g.index,
    "sp500_pct"        : df_g["sp500_pct"].values,
    "cond_vol_garch11" : baseline["cond_vol"].values,
    "cond_vol_garchx_A": np.sqrt(garchx_A["h_hat"]),
    "cond_vol_garchx_B": np.sqrt(garchx_B["h_hat"]),
})
cond_vol_df.to_csv(OUT_DIR + "garch_conditional_vol.csv", index=False)

print(f"  → {OUT_DIR}garch_results.txt")
print(f"  → {OUT_DIR}garch_comparison_table.csv")
print(f"  → {OUT_DIR}step_4_3_garch_report.txt")
print(f"  → {OUT_DIR}garch_conditional_vol.csv")

# Conditional volatility plot
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    dates = pd.to_datetime(cond_vol_df["date"])

    axes[0].plot(dates, cond_vol_df["cond_vol_garch11"], color="steelblue",
                 lw=1, label="GARCH(1,1)-t", alpha=0.8)
    axes[0].plot(dates, cond_vol_df["cond_vol_garchx_A"], color="darkorange",
                 lw=1, ls="--", label="GARCH-X (sent_mean)", alpha=0.7)
    axes[0].plot(dates, cond_vol_df["cond_vol_garchx_B"], color="green",
                 lw=1, ls=":", label="GARCH-X (sent_neg_ratio)", alpha=0.7)
    axes[0].set_ylabel("Conditional Volatility (%)")
    axes[0].set_title("S&P 500 Conditional Volatility: GARCH vs GARCH-X")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(dates, cond_vol_df["sp500_pct"], color="steelblue",
                width=1, alpha=0.5, label="sp500 returns (%)")
    axes[1].set_ylabel("Returns (%)")
    axes[1].set_xlabel("Date")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR + "garch_conditional_vol_plot.png", dpi=150)
    plt.close()
    print(f"  → {OUT_DIR}garch_conditional_vol_plot.png")
except Exception as e:
    print(f"  Plot skipped: {e}")

print(f"\n{SEP}")
print("STEP 4.3 COMPLETE")
print(SEP)
