"""
Step 4.2b — Restricted Bivariate VAR (stability fix)
Thesis: US Financial Narrative Transmission to Colombian Markets

Spec 1: Trivariate  — sent_mean, sp500_ret, colcap_ret
Spec 2: Quadrivariate — sent_mean, vix_change, sp500_ret, colcap_ret
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import statsmodels.api as sm
from statsmodels.tsa.api import VAR

DATA_PATH = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/master_dataset_final.csv"
OUT_DIR   = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/"

SEP  = "=" * 72
SEP2 = "─" * 72

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def run_spec(label, var_vars, df_full, maxlags=5, n_boot=1000,
             horizon=10, report_days=(0,1,2,3,5,10)):
    """Fit VAR, run all diagnostics, return result bundle."""

    df_v = df_full[["date"] + var_vars].dropna().copy().set_index("date")
    N = len(df_v)
    var_idx = {v: i for i, v in enumerate(var_vars)}

    print(f"\n{SEP}")
    print(f"SPEC {label} — Variables: {var_vars}")
    print(f"{SEP}")
    print(f"N = {N}  |  {df_v.index.min().date()} → {df_v.index.max().date()}")

    # ── Lag selection ──────────────────────────────────────────
    sel = VAR(df_v).select_order(maxlags=maxlags)
    print(f"\n{SEP2}")
    print("LAG ORDER SELECTION")
    print(SEP2)
    print(sel.summary())

    aic_lag = sel.aic
    bic_lag = sel.bic
    # Enforce min lag = 1
    aic_use = max(aic_lag, 1)
    bic_use = max(bic_lag, 1)
    print(f"AIC={aic_lag}  BIC={bic_lag}  → testing AIC={aic_use}, BIC={bic_use}")

    # Try AIC first; if unstable, fall back to BIC, then VAR(1)
    optimal = None
    res     = None
    for try_lag, try_label in [(aic_use, "AIC"), (bic_use, "BIC"), (1, "VAR(1) fallback")]:
        r_try = VAR(df_v).fit(try_lag)
        mod_try = np.abs(r_try.roots)
        if all(mod_try < 1.0):
            optimal = try_lag
            res     = r_try
            print(f"  → {try_label} lag={try_lag} is STABLE ✓ — using this")
            break
        else:
            print(f"  → {try_label} lag={try_lag} UNSTABLE (max modulus={max(mod_try):.4f}), trying next...")

    if res is None:
        # All candidates unstable — use VAR(1) regardless
        optimal = 1
        res     = VAR(df_v).fit(1)
        print(f"  → All lags unstable; proceeding with VAR(1) and flagging result")
    print(f"  Final lag order: {optimal}")
    print(f"\n{SEP2}")
    print(f"VAR({optimal}) ESTIMATION")
    print(SEP2)
    print(res.summary())

    # ── Stability ─────────────────────────────────────────────
    print(f"\n{SEP2}")
    print("STABILITY CHECK")
    print(SEP2)
    moduli = np.abs(res.roots)
    stable = bool(res.is_stable(verbose=False))
    print(f"Eigenvalue moduli (n={len(moduli)}): "
          f"max={max(moduli):.6f}  min={min(moduli):.6f}")
    for i, (r, m) in enumerate(
            sorted(zip(res.roots, moduli), key=lambda x: -x[1])):
        flag = " ← OUTSIDE" if m >= 1.0 else " ✓"
        print(f"  [{i+1:2d}] modulus={m:.6f}  eigenvalue={r:.6f}{flag}")
    print(f"\n→ {'STABLE ✓' if stable else 'UNSTABLE ✗'}")

    # ── Equation R² ───────────────────────────────────────────
    print(f"\n{SEP2}")
    print("EQUATION R² SUMMARY")
    print(SEP2)
    eq_r2 = {}
    for vn in var_vars:
        resid = res.resid[vn]
        y_eq  = df_v[vn].iloc[res.k_ar:]
        ss_res = (resid**2).sum()
        ss_tot = ((y_eq - y_eq.mean())**2).sum()
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
        eq_r2[vn] = r2
        print(f"  {vn:<22}: R² = {r2:.4f}")

    # ── Granger causality ─────────────────────────────────────
    print(f"\n{SEP2}")
    print("GRANGER CAUSALITY (block Wald tests)")
    print(SEP2)
    gc_rows = []
    pairs = [(c, e) for c in var_vars for e in var_vars if c != e]
    print(f"  {'Cause → Effect':<35} {'Chi²':>8} {'df':>4} {'p-value':>10}  sig")
    print(f"  {'-'*62}")
    for cause, effect in pairs:
        try:
            gc = res.test_causality(effect, causing=cause, kind="wald")
            pv  = gc.pvalue
            c2  = gc.test_statistic
            df_ = gc.df
            sig = "***" if pv<0.01 else ("**" if pv<0.05 else ("*" if pv<0.10 else ""))
            lbl = f"{cause} → {effect}"
            print(f"  {lbl:<35} {c2:>8.3f} {df_:>4} {pv:>10.4f}  {sig}")
            gc_rows.append({"spec": label, "cause": cause, "effect": effect,
                            "chi2": round(c2,4), "df": df_,
                            "p_value": round(pv,4), "sig": sig})
        except Exception as e:
            print(f"  {cause} → {effect}: ERROR {e}")

    # ── IRF with bootstrap CI ─────────────────────────────────
    print(f"\n{SEP2}")
    print(f"IRF (Cholesky, horizon={horizon}, bootstrap CI n={n_boot})")
    print(SEP2)

    irf_obj  = res.irf(horizon)
    orth_irf = irf_obj.orth_irfs   # (horizon+1, n_vars, n_vars)

    # ── Bootstrap CI: proper residual bootstrap (statsmodels errband_mc
    #    uses fixed parameters so produces zero variance; implement manually)
    has_ci     = False
    lower_band = None
    upper_band = None
    print(f"  Running residual bootstrap CI ({n_boot} reps)...")
    try:
        rng          = np.random.default_rng(42)
        K_b          = res.neqs
        p_b          = res.k_ar
        coefs_b      = res.coefs                # (p, K, K)
        trend_params = res.params               # DataFrame
        resids_b     = res.resid.values         # (T-p, K)
        T_eff        = resids_b.shape[0]
        y_all_b      = df_v.values              # (T, K)

        # Pre-build constant vector
        c_vec = np.zeros(K_b)
        for eq_i, eq_name in enumerate(df_v.columns):
            if "const" in trend_params.index:
                c_vec[eq_i] = trend_params.loc["const", eq_name]

        boot_irfs = np.zeros((n_boot, horizon + 1, K_b, K_b))

        for b in range(n_boot):
            # Draw residuals with replacement
            idx = rng.integers(0, T_eff, size=T_eff)
            e_b = resids_b[idx]

            # Simulate new series
            y_b      = np.zeros((T_eff + p_b, K_b))
            y_b[:p_b] = y_all_b[:p_b]
            for t in range(T_eff):
                y_hat = c_vec.copy()
                for lag in range(p_b):
                    y_hat += coefs_b[lag] @ y_b[p_b + t - lag - 1]
                y_b[p_b + t] = y_hat + e_b[t]

            # Re-estimate VAR on simulated series
            df_boot = pd.DataFrame(y_b, columns=df_v.columns)
            try:
                r_b   = VAR(df_boot).fit(p_b, trend="c")
                irf_b = r_b.irf(horizon)
                boot_irfs[b] = irf_b.orth_irfs
            except Exception:
                boot_irfs[b] = orth_irf   # fallback: point estimate

        lower_band = np.percentile(boot_irfs, 2.5,  axis=0)
        upper_band = np.percentile(boot_irfs, 97.5, axis=0)
        has_ci     = True
        print(f"  Residual bootstrap CI computed ({n_boot} reps, 95%)")
    except Exception as e:
        print(f"  Bootstrap failed ({e}); computing analytical ±1.96·SE CI")
        try:
            irf_se     = irf_obj.stderr(orth=True)
            lower_band = orth_irf - 1.96 * irf_se
            upper_band = orth_irf + 1.96 * irf_se
            has_ci     = True
            print(f"  Analytical CI (±1.96·SE) applied")
        except Exception as e2:
            print(f"  CI unavailable: {e2}")

    # Pairs to report
    irf_pairs = []
    irf_pairs.append(("sent_mean", "colcap_ret"))
    irf_pairs.append(("sp500_ret",  "colcap_ret"))
    if "vix_change" in var_vars:
        irf_pairs.append(("vix_change", "colcap_ret"))
        irf_pairs.append(("sent_mean",  "sp500_ret"))

    irf_rows = []
    for shock_name, resp_name in irf_pairs:
        if shock_name not in var_idx or resp_name not in var_idx:
            continue
        s_idx = var_idx[shock_name]
        r_idx = var_idx[resp_name]

        print(f"\n  [{shock_name} → {resp_name}]")
        hdr = f"  {'Day':<6} {'IRF':>12}"
        if has_ci:
            hdr += f"  {'CI_lo':>12}  {'CI_hi':>12}  {'Sig?'}"
        print(hdr)
        print(f"  {'-'*65}")

        cum = 0.0
        sig_days = []
        for h in range(horizon + 1):
            pt = orth_irf[h, r_idx, s_idx]
            cum += pt
            if h in report_days:
                row_str = f"  {h:<6} {pt:>12.7f}"
                sig_flag = ""
                if has_ci:
                    lo = lower_band[h, r_idx, s_idx]
                    hi = upper_band[h, r_idx, s_idx]
                    excl = (lo > 0) or (hi < 0)
                    sig_flag = " ***" if excl else ""
                    row_str += f"  {lo:>12.7f}  {hi:>12.7f}{sig_flag}"
                    if excl:
                        sig_days.append(h)
                print(row_str)
            irf_rows.append({
                "spec": label,
                "shock": shock_name,
                "response": resp_name,
                "horizon": h,
                "irf": round(pt, 8),
                "ci_lo": round(lower_band[h, r_idx, s_idx], 8) if has_ci else np.nan,
                "ci_hi": round(upper_band[h, r_idx, s_idx], 8) if has_ci else np.nan,
                "ci_excl_zero": int((lower_band[h,r_idx,s_idx]>0 or
                                     upper_band[h,r_idx,s_idx]<0)) if has_ci else np.nan,
            })

        print(f"  Cumulative (days 0-{horizon}): {cum:.7f}")
        if has_ci and sig_days:
            print(f"  CI excludes zero at days: {sig_days}")
        elif has_ci:
            print(f"  CI never excludes zero (no significant days)")

    # ── FEVD ──────────────────────────────────────────────────
    print(f"\n{SEP2}")
    print("FEVD of colcap_ret")
    print(SEP2)

    fevd_obj = res.fevd(horizon)
    fevd_arr = fevd_obj.decomp   # (n_vars, horizon, n_vars)
    c_idx    = var_idx["colcap_ret"]

    horizons_rep = [1, 5, 10]
    fevd_rows = []

    print(f"\n  {'Variable':<22}", end="")
    for h in horizons_rep:
        print(f"  {'h='+str(h):>8}", end="")
    print()
    print(f"  {'-'*50}")

    for shock_name in var_vars:
        s_idx = var_idx[shock_name]
        print(f"  {shock_name:<22}", end="")
        for h in horizons_rep:
            pct = fevd_arr[c_idx, h-1, s_idx] * 100
            print(f"  {pct:>7.2f}%", end="")
            fevd_rows.append({"spec": label, "response": "colcap_ret",
                              "shock": shock_name, "horizon": h,
                              "pct": round(pct, 4)})
        print()

    print(f"\n  Sentiment contribution to colcap_ret FEVD:")
    for h in horizons_rep:
        sm_pct = fevd_arr[c_idx, h-1, var_idx["sent_mean"]] * 100
        print(f"    h={h}: sent_mean = {sm_pct:.3f}%")

    return {
        "label": label,
        "var_vars": var_vars,
        "N": N,
        "optimal_lag": optimal,
        "stable": stable,
        "max_modulus": float(max(moduli)),
        "eq_r2": eq_r2,
        "gc_rows": gc_rows,
        "irf_rows": irf_rows,
        "fevd_rows": fevd_rows,
        "res": res,
    }


# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# ─────────────────────────────────────────────────────────────
# RUN SPECS
# ─────────────────────────────────────────────────────────────
spec1 = run_spec(
    label="1 (Trivariate)",
    var_vars=["sent_mean", "sp500_ret", "colcap_ret"],
    df_full=df,
    maxlags=5,
    n_boot=1000,
    horizon=10,
    report_days=(0,1,2,3,5,10),
)

spec2 = run_spec(
    label="2 (Quadrivariate)",
    var_vars=["sent_mean", "vix_change", "sp500_ret", "colcap_ret"],
    df_full=df,
    maxlags=5,
    n_boot=1000,
    horizon=10,
    report_days=(0,1,2,3,5,10),
)

# ─────────────────────────────────────────────────────────────
# CROSS-SPEC COMPARISON
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("CROSS-SPECIFICATION COMPARISON SUMMARY")
print(SEP)

print(f"\n{'Metric':<45} {'Spec1':>12} {'Spec2':>12}")
print(f"{'─'*70}")

for spec in [spec1, spec2]:
    pass  # populated below

def get_gc(spec, cause, effect):
    for r in spec["gc_rows"]:
        if r["cause"] == cause and r["effect"] == effect:
            return r["p_value"], r["sig"]
    return np.nan, ""

def get_fevd(spec, shock, h):
    for r in spec["fevd_rows"]:
        if r["shock"] == shock and r["horizon"] == h:
            return r["pct"]
    return np.nan

def get_irf(spec, shock, resp, h):
    for r in spec["irf_rows"]:
        if r["shock"] == shock and r["response"] == resp and r["horizon"] == h:
            return r["irf"], r.get("ci_lo", np.nan), r.get("ci_hi", np.nan)
    return np.nan, np.nan, np.nan

metrics = [
    ("N observations",           spec1["N"],            spec2["N"]),
    ("Optimal lag (AIC)",        spec1["optimal_lag"],  spec2["optimal_lag"]),
    ("STABLE?",                  spec1["stable"],       spec2["stable"]),
    ("Max eigenvalue modulus",   f"{spec1['max_modulus']:.4f}",
                                 f"{spec2['max_modulus']:.4f}"),
    ("R²: colcap_ret",           f"{spec1['eq_r2']['colcap_ret']:.4f}",
                                 f"{spec2['eq_r2']['colcap_ret']:.4f}"),
    ("R²: sp500_ret",            f"{spec1['eq_r2']['sp500_ret']:.4f}",
                                 f"{spec2['eq_r2']['sp500_ret']:.4f}"),
    ("GC: sent→colcap p-val",    f"{get_gc(spec1,'sent_mean','colcap_ret')[0]:.4f}",
                                 f"{get_gc(spec2,'sent_mean','colcap_ret')[0]:.4f}"),
    ("GC: sp500→colcap p-val",   f"{get_gc(spec1,'sp500_ret','colcap_ret')[0]:.4f}",
                                 f"{get_gc(spec2,'sp500_ret','colcap_ret')[0]:.4f}"),
    ("IRF sent→colcap h=0",      f"{get_irf(spec1,'sent_mean','colcap_ret',0)[0]:.6f}",
                                 f"{get_irf(spec2,'sent_mean','colcap_ret',0)[0]:.6f}"),
    ("IRF sent→colcap h=1",      f"{get_irf(spec1,'sent_mean','colcap_ret',1)[0]:.6f}",
                                 f"{get_irf(spec2,'sent_mean','colcap_ret',1)[0]:.6f}"),
    ("IRF sent→colcap cum(0-10)",
        f"{sum(r['irf'] for r in spec1['irf_rows'] if r['shock']=='sent_mean' and r['response']=='colcap_ret'):.6f}",
        f"{sum(r['irf'] for r in spec2['irf_rows'] if r['shock']=='sent_mean' and r['response']=='colcap_ret'):.6f}",
    ),
    ("FEVD sent_mean h=1 (%)",   f"{get_fevd(spec1,'sent_mean',1):.3f}%",
                                 f"{get_fevd(spec2,'sent_mean',1):.3f}%"),
    ("FEVD sent_mean h=5 (%)",   f"{get_fevd(spec1,'sent_mean',5):.3f}%",
                                 f"{get_fevd(spec2,'sent_mean',5):.3f}%"),
    ("FEVD sent_mean h=10 (%)",  f"{get_fevd(spec1,'sent_mean',10):.3f}%",
                                 f"{get_fevd(spec2,'sent_mean',10):.3f}%"),
    ("FEVD sp500 h=10 (%)",      f"{get_fevd(spec1,'sp500_ret',10):.3f}%",
                                 f"{get_fevd(spec2,'sp500_ret',10):.3f}%"),
]
if "vix_change" in spec2["var_vars"]:
    metrics.append(("FEVD vix_change h=10 (%)", "N/A",
                    f"{get_fevd(spec2,'vix_change',10):.3f}%"))
    metrics.append(("GC: vix→colcap p-val", "N/A",
                    f"{get_gc(spec2,'vix_change','colcap_ret')[0]:.4f}"))

for name, v1, v2 in metrics:
    print(f"{name:<45} {str(v1):>12} {str(v2):>12}")

# ─────────────────────────────────────────────────────────────
# SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SAVING OUTPUTS")
print(SEP)

# ── var_restricted_irf.csv ──
all_irf_rows = spec1["irf_rows"] + spec2["irf_rows"]
pd.DataFrame(all_irf_rows).to_csv(OUT_DIR + "var_restricted_irf.csv", index=False)

# ── var_restricted_results.txt ──
with open(OUT_DIR + "var_restricted_results.txt", "w") as f:
    f.write("=" * 72 + "\n")
    f.write("STEP 4.2b — RESTRICTED VAR RESULTS\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 72 + "\n\n")

    for spec in [spec1, spec2]:
        f.write(f"\n{'─'*72}\n")
        f.write(f"SPEC {spec['label']}\n")
        f.write(f"Variables: {spec['var_vars']}\n")
        f.write(f"N={spec['N']}  |  Optimal lag={spec['optimal_lag']}\n")
        f.write(f"Stable: {spec['stable']}  |  Max eigenvalue modulus: {spec['max_modulus']:.6f}\n\n")

        f.write("Equation R²:\n")
        for vn, r2 in spec["eq_r2"].items():
            f.write(f"  {vn:<22}: {r2:.4f}\n")

        f.write("\nGranger Causality:\n")
        f.write(f"  {'Cause → Effect':<35} {'Chi²':>8} {'df':>4} {'p':>8}  sig\n")
        f.write(f"  {'─'*60}\n")
        for r in spec["gc_rows"]:
            f.write(f"  {r['cause']+' → '+r['effect']:<35} {r['chi2']:>8.3f} "
                    f"{r['df']:>4} {r['p_value']:>8.4f}  {r['sig']}\n")

        f.write("\nIRF sent_mean → colcap_ret:\n")
        f.write(f"  {'Day':<6} {'IRF':>12}  {'CI_lo':>12}  {'CI_hi':>12}  {'Sig?'}\n")
        f.write(f"  {'─'*55}\n")
        for r in spec["irf_rows"]:
            if r["shock"] == "sent_mean" and r["response"] == "colcap_ret":
                sig = " ***" if r.get("ci_excl_zero") else ""
                ci_lo = r.get("ci_lo", float("nan"))
                ci_hi = r.get("ci_hi", float("nan"))
                f.write(f"  {r['horizon']:<6} {r['irf']:>12.7f}  "
                        f"{ci_lo:>12.7f}  {ci_hi:>12.7f}{sig}\n")

        f.write("\nFEVD colcap_ret:\n")
        f.write(f"  {'Variable':<22} {'h=1':>8} {'h=5':>8} {'h=10':>8}\n")
        f.write(f"  {'─'*50}\n")
        fevd_pivot = {}
        for r in spec["fevd_rows"]:
            fevd_pivot.setdefault(r["shock"], {})[r["horizon"]] = r["pct"]
        for vn in spec["var_vars"]:
            d = fevd_pivot.get(vn, {})
            f.write(f"  {vn:<22} {d.get(1,0):>7.2f}% {d.get(5,0):>7.2f}% {d.get(10,0):>7.2f}%\n")

    f.write(f"\n\n{'─'*72}\n")
    f.write("CROSS-SPECIFICATION COMPARISON\n")
    f.write(f"{'─'*72}\n")
    f.write(f"{'Metric':<45} {'Spec1':>12} {'Spec2':>12}\n")
    f.write(f"{'─'*70}\n")
    for name, v1, v2 in metrics:
        f.write(f"{name:<45} {str(v1):>12} {str(v2):>12}\n")

print(f"  → {OUT_DIR}var_restricted_results.txt")
print(f"  → {OUT_DIR}var_restricted_irf.csv")

# ── IRF plots ──
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    colors = {"Spec 1": "steelblue", "Spec 2": "darkorange"}

    plot_cfg = [
        # (spec, shock, resp, ax_row, ax_col, title)
        (spec1, "sent_mean",  "colcap_ret", 0, 0, "S1: sent_mean → colcap"),
        (spec1, "sp500_ret",  "colcap_ret", 0, 1, "S1: sp500_ret → colcap"),
        (spec1, "sent_mean",  "sp500_ret",  0, 2, "S1: sent_mean → sp500"),
        (spec2, "sent_mean",  "colcap_ret", 1, 0, "S2: sent_mean → colcap"),
        (spec2, "vix_change", "colcap_ret", 1, 1, "S2: vix_change → colcap"),
        (spec2, "sp500_ret",  "colcap_ret", 1, 2, "S2: sp500_ret → colcap"),
    ]

    days = np.arange(11)
    for spec, shock, resp, row, col, title in plot_cfg:
        ax = axes[row, col]
        irf_dict = {r["horizon"]: r for r in spec["irf_rows"]
                    if r["shock"] == shock and r["response"] == resp}
        if not irf_dict:
            ax.set_visible(False)
            continue
        pts  = [irf_dict[h]["irf"]    for h in days]
        los  = [irf_dict[h].get("ci_lo", np.nan) for h in days]
        his  = [irf_dict[h].get("ci_hi", np.nan) for h in days]
        spec_n = "1" if spec is spec1 else "2"
        col_c = colors[f"Spec {spec_n}"]
        ax.plot(days, pts, color=col_c, lw=1.8, marker="o", ms=4, zorder=3)
        if not any(np.isnan(los)):
            ax.fill_between(days, los, his, alpha=0.2, color=col_c)
        ax.axhline(0, color="red", lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Trading days")
        ax.set_ylabel("Response")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Restricted VAR — Orthogonalized IRFs (95% Bootstrap CI)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR + "var_restricted_irf_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {OUT_DIR}var_restricted_irf_plots.png")
except Exception as e:
    print(f"  IRF plot skipped: {e}")

print(f"\n{SEP}")
print("STEP 4.2b COMPLETE")
print(SEP)
