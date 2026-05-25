"""
Step 5.3 — Formal Asymmetry Analysis
Thesis: US Financial Narrative Transmission to Colombian Markets

Test whether negative US shocks transmit to Colombia with greater
magnitude than positive shocks (asymmetric amplification hypothesis).
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv("master_dataset_final.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

def sig_star(p):
    if p is None or (isinstance(p, float) and np.isnan(p)): return ""
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

def wald_test_equal(res, var1, var2):
    """Test H0: coef[var1] = coef[var2] via Wald test. Returns (F, p)."""
    params = list(res.params.index)
    R = np.zeros((1, len(params)))
    R[0, params.index(var1)]  =  1
    R[0, params.index(var2)]  = -1
    wald = res.wald_test(R, use_f=True)
    return float(wald.statistic), float(wald.pvalue)

print("=" * 76)
print("STEP 5.3 — FORMAL ASYMMETRY ANALYSIS")
print("=" * 76)

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — DEFINE SHOCK DIRECTION DUMMIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 76)
print("TASK 1 — SHOCK DIRECTION DUMMIES")
print("─" * 76)

df["sp500_pos"] = (df["sp500_ret"] > 0).astype(float)
df["sp500_neg"] = (df["sp500_ret"] < 0).astype(float)

# Signed decomposition: both expressed so their coefficients capture
# the same-direction pass-through (both should be positive if transmission exists)
df["sp500_ret_pos"] = df["sp500_ret"] * df["sp500_pos"]   # positive on up-days, 0 on down
df["sp500_ret_neg"] = df["sp500_ret"] * df["sp500_neg"]   # negative on down-days, 0 on up
# For interpretability we also keep the absolute version
df["sp500_ret_negabs"] = df["sp500_ret_neg"].abs()        # magnitude of negative shock

# Sentiment interactions
df["sent_sp500pos"] = df["sent_mean"] * df["sp500_pos"]
df["sent_sp500neg"] = df["sent_mean"] * df["sp500_neg"]

# VIX decomposition
df["vix_pos"] = df["vix_change"].clip(lower=0)   # spikes only
df["vix_neg"] = df["vix_change"].clip(upper=0)   # drops only

n_pos = int(df["sp500_pos"].sum())
n_neg = int(df["sp500_neg"].sum())
n_zer = int((df["sp500_ret"] == 0).sum())
print(f"  sp500_ret > 0 (positive days) : {n_pos}  ({100*n_pos/len(df.dropna(subset=['sp500_ret'])):.1f}%)")
print(f"  sp500_ret < 0 (negative days) : {n_neg}  ({100*n_neg/len(df.dropna(subset=['sp500_ret'])):.1f}%)")
print(f"  sp500_ret = 0 (zero days)     : {n_zer}")
print(f"  Mean |sp500_ret| on pos days  : {df.loc[df['sp500_pos']==1,'sp500_ret'].mean()*100:.3f}%")
print(f"  Mean |sp500_ret| on neg days  : {df.loc[df['sp500_neg']==1,'sp500_ret'].abs().mean()*100:.3f}%")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — ASYMMETRIC OLS: colcap_ret
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 2 — ASYMMETRIC TRANSMISSION: colcap_ret")
print("=" * 76)

BASE_VARS = ["colcap_ret", "sp500_ret", "sp500_ret_pos", "sp500_ret_neg",
             "sent_mean", "vix_change", "sp500_pos", "sp500_neg",
             "sent_sp500pos", "sent_sp500neg"]
d_col = df[BASE_VARS].dropna()

# ── Model 1: Symmetric baseline ───────────────────────────────────────────────
m1_X = sm.add_constant(d_col[["sp500_ret", "sent_mean", "vix_change"]])
m1   = sm.OLS(d_col["colcap_ret"], m1_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

print(f"\n  ── Model 1: Symmetric baseline (colcap_ret ~ sp500 + sentiment + vix) ──")
print(f"    N={int(m1.nobs)}  R²={m1.rsquared:.4f}  AIC={m1.aic:.1f}")
for var in ["sp500_ret", "sent_mean", "vix_change"]:
    c = m1.params[var]; p = m1.pvalues[var]
    print(f"    {var:<22} β={c:+.5f}  p={p:.4f}{sig_star(p)}")

# ── Model 2: Asymmetric sp500 transmission ────────────────────────────────────
# Use signed versions: β_pos captures pos-day pass-through, β_neg captures neg-day
# Include sp500_neg dummy to absorb intercept shift on negative days
m2_X = sm.add_constant(d_col[["sp500_ret_pos", "sp500_ret_neg",
                               "sp500_neg",       # intercept shift
                               "sent_mean", "vix_change"]])
m2   = sm.OLS(d_col["colcap_ret"], m2_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

b_pos = m2.params["sp500_ret_pos"]
b_neg = m2.params["sp500_ret_neg"]
p_pos = m2.pvalues["sp500_ret_pos"]
p_neg = m2.pvalues["sp500_ret_neg"]

# Wald test β+ = β-
wald_F, wald_p = wald_test_equal(m2, "sp500_ret_pos", "sp500_ret_neg")

print(f"\n  ── Model 2: Asymmetric sp500 transmission ──")
print(f"    N={int(m2.nobs)}  R²={m2.rsquared:.4f}  AIC={m2.aic:.1f}")
print(f"    β+ (positive days): {b_pos:+.5f}  p={p_pos:.4f}{sig_star(p_pos)}")
print(f"    β- (negative days): {b_neg:+.5f}  p={p_neg:.4f}{sig_star(p_neg)}")
for v in ["sp500_neg","sent_mean","vix_change"]:
    c = m2.params[v]; p = m2.pvalues[v]
    print(f"    {v:<22} β={c:+.5f}  p={p:.4f}{sig_star(p)}")
print(f"\n    H₀: β+ = β-  →  Wald F={wald_F:.3f}  p={wald_p:.4f}{sig_star(wald_p)}")
asym_col = wald_p < 0.05
print(f"    Asymmetry {'CONFIRMED (p<0.05)' if asym_col else 'NOT confirmed (p≥0.05)'}")
if b_neg < b_pos:
    # More negative β on neg days → larger pass-through
    ratio = abs(b_neg) / max(abs(b_pos), 1e-10)
    print(f"    |β-| / |β+| = {ratio:.2f}x  → negative shocks transmit {ratio:.2f}x larger")

# ── Model 3: Sentiment interaction ────────────────────────────────────────────
m3_X = sm.add_constant(d_col[["sp500_ret_pos", "sp500_ret_neg",
                               "sp500_neg",
                               "sent_sp500pos", "sent_sp500neg",
                               "vix_change"]])
m3   = sm.OLS(d_col["colcap_ret"], m3_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

gp = m3.params["sent_sp500pos"]; pp = m3.pvalues["sent_sp500pos"]
gn = m3.params["sent_sp500neg"]; pn = m3.pvalues["sent_sp500neg"]
wald_sent_F, wald_sent_p = wald_test_equal(m3, "sent_sp500pos", "sent_sp500neg")

print(f"\n  ── Model 3: Sentiment × Direction interaction ──")
print(f"    N={int(m3.nobs)}  R²={m3.rsquared:.4f}  AIC={m3.aic:.1f}")
print(f"    β+ (positive days)   : {m3.params['sp500_ret_pos']:+.5f}  p={m3.pvalues['sp500_ret_pos']:.4f}{sig_star(m3.pvalues['sp500_ret_pos'])}")
print(f"    β- (negative days)   : {m3.params['sp500_ret_neg']:+.5f}  p={m3.pvalues['sp500_ret_neg']:.4f}{sig_star(m3.pvalues['sp500_ret_neg'])}")
print(f"    γ+ (sent × pos days) : {gp:+.5f}  p={pp:.4f}{sig_star(pp)}")
print(f"    γ- (sent × neg days) : {gn:+.5f}  p={pn:.4f}{sig_star(pn)}")
print(f"    H₀: γ+ = γ-  →  Wald F={wald_sent_F:.3f}  p={wald_sent_p:.4f}{sig_star(wald_sent_p)}")
if gn < gp:
    print("    → Sentiment amplifies NEGATIVE shocks more than positive (γ- < γ+)")
else:
    print("    → Sentiment does NOT amplify negative shocks more (γ- ≥ γ+)")

# ── Model 2 AIC comparison
aic_m1 = m1.aic; aic_m2 = m2.aic; aic_m3 = m3.aic
print(f"\n  Model AIC comparison:")
print(f"    Model 1 (symmetric)           : AIC={aic_m1:.1f}")
print(f"    Model 2 (asymmetric β)        : AIC={aic_m2:.1f}  ΔAIC={aic_m2-aic_m1:+.1f}")
print(f"    Model 3 (asymmetric β + γ)    : AIC={aic_m3:.1f}  ΔAIC={aic_m3-aic_m1:+.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — ASYMMETRIC TRANSMISSION: usdcop_ret
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 3 — ASYMMETRIC TRANSMISSION: usdcop_ret")
print("=" * 76)

USD_VARS = ["usdcop_ret", "sp500_ret", "sp500_ret_pos", "sp500_ret_neg",
            "sent_mean", "vix_change", "sp500_neg", "dxy_ret"]
d_usd = df[USD_VARS].dropna()

# Model U1: symmetric
u1_X = sm.add_constant(d_usd[["sp500_ret", "sent_mean", "vix_change", "dxy_ret"]])
u1   = sm.OLS(d_usd["usdcop_ret"], u1_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

print(f"\n  ── Model U1: Symmetric baseline (usdcop_ret ~ sp500 + sentiment + vix + dxy) ──")
print(f"    N={int(u1.nobs)}  R²={u1.rsquared:.4f}  AIC={u1.aic:.1f}")
for var in ["sp500_ret", "sent_mean", "vix_change", "dxy_ret"]:
    c = u1.params[var]; p = u1.pvalues[var]
    print(f"    {var:<22} β={c:+.5f}  p={p:.4f}{sig_star(p)}")

# Model U2: asymmetric
u2_X = sm.add_constant(d_usd[["sp500_ret_pos", "sp500_ret_neg",
                               "sp500_neg", "sent_mean", "vix_change", "dxy_ret"]])
u2   = sm.OLS(d_usd["usdcop_ret"], u2_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

bu_pos = u2.params["sp500_ret_pos"]
bu_neg = u2.params["sp500_ret_neg"]
wald_u_F, wald_u_p = wald_test_equal(u2, "sp500_ret_pos", "sp500_ret_neg")

print(f"\n  ── Model U2: Asymmetric sp500 → usdcop transmission ──")
print(f"    N={int(u2.nobs)}  R²={u2.rsquared:.4f}  AIC={u2.aic:.1f}")
print(f"    β+ (positive US days): {bu_pos:+.5f}  p={u2.pvalues['sp500_ret_pos']:.4f}{sig_star(u2.pvalues['sp500_ret_pos'])}")
print(f"    β- (negative US days): {bu_neg:+.5f}  p={u2.pvalues['sp500_ret_neg']:.4f}{sig_star(u2.pvalues['sp500_ret_neg'])}")
for v in ["sp500_neg","sent_mean","vix_change","dxy_ret"]:
    c = u2.params[v]; p = u2.pvalues[v]
    print(f"    {v:<22} β={c:+.5f}  p={p:.4f}{sig_star(p)}")
print(f"\n    H₀: β+ = β-  →  Wald F={wald_u_F:.3f}  p={wald_u_p:.4f}{sig_star(wald_u_p)}")
asym_usd = wald_u_p < 0.05
print(f"    Asymmetry {'CONFIRMED (p<0.05)' if asym_usd else 'NOT confirmed (p≥0.05)'}")

# Economic interpretation: on negative US days, does USD/COP appreciate more?
# sp500_ret_neg is negative on neg days → coefficient sign determines direction
print(f"\n    Economic interpretation:")
print(f"      Positive US day (sp500 up): β+={bu_pos:+.5f}")
print(f"        → A +1% US gain → {bu_pos*100:+.3f}% change in USD/COP (COP appreciation)")
print(f"      Negative US day (sp500 down): β-={bu_neg:+.5f}")
print(f"        → A -1% US loss → {-bu_neg*100:+.3f}% change in USD/COP (COP depreciation)")
if abs(bu_neg) > abs(bu_pos):
    print(f"    → USD/COP responds MORE to negative US shocks ({abs(bu_neg)/max(abs(bu_pos),1e-10):.2f}x)")
else:
    print(f"    → USD/COP responds symmetrically or more to positive US shocks")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4 — VIX ASYMMETRY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 4 — VIX ASYMMETRY: colcap_ret")
print("=" * 76)

VIX_VARS = ["colcap_ret", "sp500_ret", "vix_pos", "vix_neg", "vix_change"]
d_vix = df[VIX_VARS].dropna()

# Model V1: symmetric VIX
v1_X = sm.add_constant(d_vix[["sp500_ret", "vix_change"]])
v1   = sm.OLS(d_vix["colcap_ret"], v1_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

# Model V2: asymmetric VIX
v2_X = sm.add_constant(d_vix[["sp500_ret", "vix_pos", "vix_neg"]])
v2   = sm.OLS(d_vix["colcap_ret"], v2_X).fit(cov_type="HAC", cov_kwds={"maxlags":5})

bv_pos = v2.params["vix_pos"]
bv_neg = v2.params["vix_neg"]
wald_v_F, wald_v_p = wald_test_equal(v2, "vix_pos", "vix_neg")

print(f"\n  ── Model V1: Symmetric VIX (colcap_ret ~ sp500 + vix_change) ──")
print(f"    N={int(v1.nobs)}  R²={v1.rsquared:.4f}  AIC={v1.aic:.1f}")
for var in ["sp500_ret","vix_change"]:
    c = v1.params[var]; p = v1.pvalues[var]
    print(f"    {var:<22} β={c:+.5f}  p={p:.4f}{sig_star(p)}")

print(f"\n  ── Model V2: Asymmetric VIX ──")
print(f"    N={int(v2.nobs)}  R²={v2.rsquared:.4f}  AIC={v2.aic:.1f}")
print(f"    β_sp500                : {v2.params['sp500_ret']:+.5f}  p={v2.pvalues['sp500_ret']:.4f}{sig_star(v2.pvalues['sp500_ret'])}")
print(f"    β_vix+ (VIX spikes)    : {bv_pos:+.5f}  p={v2.pvalues['vix_pos']:.4f}{sig_star(v2.pvalues['vix_pos'])}")
print(f"    β_vix- (VIX drops)     : {bv_neg:+.5f}  p={v2.pvalues['vix_neg']:.4f}{sig_star(v2.pvalues['vix_neg'])}")
print(f"\n    H₀: β_vix+ = β_vix-  →  Wald F={wald_v_F:.3f}  p={wald_v_p:.4f}{sig_star(wald_v_p)}")
asym_vix = wald_v_p < 0.05
print(f"    VIX asymmetry {'CONFIRMED (p<0.05)' if asym_vix else 'NOT confirmed (p≥0.05)'}")

print(f"\n    Economic interpretation:")
print(f"      VIX spike (+1 point) → {bv_pos*100:+.3f}% colcap_ret")
print(f"      VIX drop  (-1 point) → {bv_neg*100:+.3f}% colcap_ret  (as +1 pt drop)")
if abs(bv_pos) > abs(bv_neg):
    print(f"    → VIX SPIKES hurt ColCap more ({abs(bv_pos)/max(abs(bv_neg),1e-10):.2f}x) than VIX drops help")
else:
    print(f"    → VIX drops and spikes have comparable effects on ColCap")

print(f"\n    AIC comparison:")
print(f"      V1 (symmetric VIX) : AIC={v1.aic:.1f}")
print(f"      V2 (asymmetric VIX): AIC={v2.aic:.1f}  ΔAIC={v2.aic-v1.aic:+.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 5 — SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 5 — ASYMMETRY SUMMARY TABLE")
print("=" * 76)

summary_rows = [
    # (Variable, Dep, β+/β_pos, β-/β_neg, Wald p, Model)
    ("sp500_ret → colcap",  "colcap_ret",  b_pos,  b_neg,  wald_p,   "Model 2"),
    ("sp500_ret → usdcop",  "usdcop_ret",  bu_pos, bu_neg, wald_u_p, "Model U2"),
    ("vix_change → colcap", "colcap_ret",  bv_pos, bv_neg, wald_v_p, "Model V2"),
]

print(f"\n  {'Variable':<28} {'β+ / β_pos':>12} {'β- / β_neg':>12} {'Wald p':>9}  Asymmetry?")
print("  " + "─" * 72)
for var, dep, bplus, bminus, wp, model in summary_rows:
    wp_str = f"{wp:.4f}{sig_star(wp)}"
    confirmed = "YES ***" if wp < 0.01 else ("YES **" if wp < 0.05 else
                ("marginal *" if wp < 0.10 else "No"))
    ratio = abs(bminus) / max(abs(bplus), 1e-10)
    ratio_str = f"({ratio:.2f}x)" if wp < 0.10 else ""
    print(f"  {var:<28} {bplus:>+12.5f} {bminus:>+12.5f} {wp_str:>10}  {confirmed} {ratio_str}")

print(f"\n  Note on sign conventions:")
print(f"    sp500 models: β+ is pass-through on up-days; β- is pass-through on down-days")
print(f"    Both use signed sp500_ret, so more negative β- = larger downside transmission")
print(f"    VIX model: β_vix+ from clipped positive changes; β_vix- from clipped negative changes")

# Narrative summary
print(f"\n  ── Key findings ──")
print(f"  1. sp500 → colcap asymmetry: Wald p={wald_p:.4f}  → {'CONFIRMED' if asym_col else 'not confirmed'}")
if asym_col:
    print(f"     |β-|={abs(b_neg):.5f} vs |β+|={abs(b_pos):.5f}: negative shocks {abs(b_neg)/max(abs(b_pos),1e-10):.2f}x larger")
print(f"  2. sp500 → usdcop asymmetry: Wald p={wald_u_p:.4f}  → {'CONFIRMED' if asym_usd else 'not confirmed'}")
print(f"  3. VIX → colcap asymmetry:  Wald p={wald_v_p:.4f}  → {'CONFIRMED' if asym_vix else 'not confirmed'}")
print(f"  4. Sentiment interaction: γ+={gp:.5f} vs γ-={gn:.5f}  Wald p={wald_sent_p:.4f}")
if wald_sent_p < 0.10:
    print(f"     → Sentiment differentially amplifies {'negative' if gn < gp else 'positive'} shocks")
else:
    print(f"     → No differential sentiment amplification by shock direction")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 6 — SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("TASK 6 — SAVING OUTPUTS")
print("=" * 76)

# ── Report ────────────────────────────────────────────────────────────────────
lines = []
lines.append("=" * 76)
lines.append("STEP 5.3 — FORMAL ASYMMETRY ANALYSIS")
lines.append("Thesis: US Financial Narrative Transmission to Colombian Markets")
lines.append("=" * 76)

lines.append("\n━━━ TASK 1: SHOCK DIRECTION DUMMIES ━━━")
lines.append(f"  Positive days (sp500 > 0): {n_pos}")
lines.append(f"  Negative days (sp500 < 0): {n_neg}")
lines.append(f"  Mean |return| positive    : {df.loc[df['sp500_pos']==1,'sp500_ret'].mean()*100:.3f}%")
lines.append(f"  Mean |return| negative    : {df.loc[df['sp500_neg']==1,'sp500_ret'].abs().mean()*100:.3f}%")

lines.append("\n━━━ TASK 2: ASYMMETRIC TRANSMISSION — colcap_ret ━━━")
lines.append(f"  Model 1 (symmetric): N={int(m1.nobs)}  R²={m1.rsquared:.4f}  AIC={m1.aic:.1f}")
lines.append(f"    sp500_ret  β={m1.params['sp500_ret']:+.5f}  p={m1.pvalues['sp500_ret']:.4f}{sig_star(m1.pvalues['sp500_ret'])}")
lines.append(f"  Model 2 (asymmetric): N={int(m2.nobs)}  R²={m2.rsquared:.4f}  AIC={m2.aic:.1f}")
lines.append(f"    β+ (pos days)={b_pos:+.5f}  p={p_pos:.4f}{sig_star(p_pos)}")
lines.append(f"    β- (neg days)={b_neg:+.5f}  p={p_neg:.4f}{sig_star(p_neg)}")
lines.append(f"    Wald H₀: β+=β-  F={wald_F:.3f}  p={wald_p:.4f}{sig_star(wald_p)}")
lines.append(f"    Asymmetry: {'CONFIRMED' if asym_col else 'NOT confirmed'}")
lines.append(f"  Model 3 (sentiment interaction): N={int(m3.nobs)}  R²={m3.rsquared:.4f}  AIC={m3.aic:.1f}")
lines.append(f"    γ+ (sent × pos)={gp:+.5f}  p={pp:.4f}{sig_star(pp)}")
lines.append(f"    γ- (sent × neg)={gn:+.5f}  p={pn:.4f}{sig_star(pn)}")
lines.append(f"    Wald H₀: γ+=γ-  F={wald_sent_F:.3f}  p={wald_sent_p:.4f}{sig_star(wald_sent_p)}")

lines.append("\n━━━ TASK 3: ASYMMETRIC TRANSMISSION — usdcop_ret ━━━")
lines.append(f"  Model U1 (symmetric): N={int(u1.nobs)}  R²={u1.rsquared:.4f}  AIC={u1.aic:.1f}")
lines.append(f"  Model U2 (asymmetric): N={int(u2.nobs)}  R²={u2.rsquared:.4f}  AIC={u2.aic:.1f}")
lines.append(f"    β+ (pos days)={bu_pos:+.5f}  p={u2.pvalues['sp500_ret_pos']:.4f}{sig_star(u2.pvalues['sp500_ret_pos'])}")
lines.append(f"    β- (neg days)={bu_neg:+.5f}  p={u2.pvalues['sp500_ret_neg']:.4f}{sig_star(u2.pvalues['sp500_ret_neg'])}")
lines.append(f"    Wald H₀: β+=β-  F={wald_u_F:.3f}  p={wald_u_p:.4f}{sig_star(wald_u_p)}")
lines.append(f"    Asymmetry: {'CONFIRMED' if asym_usd else 'NOT confirmed'}")

lines.append("\n━━━ TASK 4: VIX ASYMMETRY ━━━")
lines.append(f"  Model V1 (symmetric VIX): AIC={v1.aic:.1f}")
lines.append(f"  Model V2 (asymmetric VIX): AIC={v2.aic:.1f}  ΔAIC={v2.aic-v1.aic:+.1f}")
lines.append(f"    β_vix+={bv_pos:+.5f}  p={v2.pvalues['vix_pos']:.4f}{sig_star(v2.pvalues['vix_pos'])}")
lines.append(f"    β_vix-={bv_neg:+.5f}  p={v2.pvalues['vix_neg']:.4f}{sig_star(v2.pvalues['vix_neg'])}")
lines.append(f"    Wald H₀: β_vix+=β_vix-  F={wald_v_F:.3f}  p={wald_v_p:.4f}{sig_star(wald_v_p)}")
lines.append(f"    VIX asymmetry: {'CONFIRMED' if asym_vix else 'NOT confirmed'}")

lines.append("\n━━━ SUMMARY TABLE ━━━")
lines.append(f"  {'Variable':<28} {'β+/β_pos':>12} {'β-/β_neg':>12} {'Wald p':>9}  Asymmetry?")
lines.append("  " + "─" * 72)
for var, dep, bplus, bminus, wp, model in summary_rows:
    wp_str    = f"{wp:.4f}{sig_star(wp)}"
    confirmed = "YES ***" if wp < 0.01 else ("YES **" if wp < 0.05 else
                ("marginal *" if wp < 0.10 else "No"))
    ratio     = abs(bminus)/max(abs(bplus),1e-10)
    ratio_str = f"({ratio:.2f}x)" if wp < 0.10 else ""
    lines.append(f"  {var:<28} {bplus:>+12.5f} {bminus:>+12.5f} {wp_str:>10}  {confirmed} {ratio_str}")

lines.append("\n━━━ INTERPRETATION ━━━")
lines.append(f"  sp500 → colcap: asymmetry {'confirmed' if asym_col else 'NOT confirmed'}"
             f" (Wald p={wald_p:.4f})")
if asym_col:
    lines.append(f"  Negative US shocks transmit {abs(b_neg)/max(abs(b_pos),1e-10):.2f}x more strongly to ColCap.")
lines.append(f"  sp500 → usdcop: asymmetry {'confirmed' if asym_usd else 'NOT confirmed'}"
             f" (Wald p={wald_u_p:.4f})")
lines.append(f"  VIX asymmetry: {'confirmed' if asym_vix else 'NOT confirmed'}"
             f" (Wald p={wald_v_p:.4f})")
lines.append(f"  Sentiment interaction: γ-={'<' if gn < gp else '>='} γ+ "
             f"(Wald p={wald_sent_p:.4f}) — "
             f"{'differential amplification confirmed' if wald_sent_p < 0.10 else 'no differential amplification'}")

report_text = "\n".join(lines)
with open("step_5_3_asymmetry_report.txt", "w") as f:
    f.write(report_text)
print("  → step_5_3_asymmetry_report.txt")

# ── CSV ───────────────────────────────────────────────────────────────────────
csv_rows = []
# Colcap models
for model_name, res_obj, dep, extra in [
        ("M1_symmetric",    m1, "colcap_ret", ["sp500_ret","sent_mean","vix_change"]),
        ("M2_asymmetric",   m2, "colcap_ret", ["sp500_ret_pos","sp500_ret_neg","sp500_neg","sent_mean","vix_change"]),
        ("M3_sent_interact",m3, "colcap_ret", ["sp500_ret_pos","sp500_ret_neg","sp500_neg","sent_sp500pos","sent_sp500neg","vix_change"]),
        ("U1_usd_sym",      u1, "usdcop_ret", ["sp500_ret","sent_mean","vix_change","dxy_ret"]),
        ("U2_usd_asym",     u2, "usdcop_ret", ["sp500_ret_pos","sp500_ret_neg","sp500_neg","sent_mean","vix_change","dxy_ret"]),
        ("V1_vix_sym",      v1, "colcap_ret", ["sp500_ret","vix_change"]),
        ("V2_vix_asym",     v2, "colcap_ret", ["sp500_ret","vix_pos","vix_neg"]),
]:
    base_row = {"model": model_name, "dep_var": dep,
                "N": int(res_obj.nobs), "R2": round(res_obj.rsquared, 4),
                "AIC": round(res_obj.aic, 2)}
    for v in extra:
        base_row[f"beta_{v}"] = round(res_obj.params.get(v, np.nan), 6)
        base_row[f"p_{v}"]    = round(res_obj.pvalues.get(v, np.nan), 4)
    csv_rows.append(base_row)

# Wald tests
wald_rows = [
    {"test": "H0_bpos_eq_bneg_colcap",  "F": round(wald_F,4),       "p": round(wald_p,4),       "confirmed": int(asym_col)},
    {"test": "H0_sent_gamma_colcap",    "F": round(wald_sent_F,4),  "p": round(wald_sent_p,4),  "confirmed": int(wald_sent_p<0.05)},
    {"test": "H0_bpos_eq_bneg_usdcop",  "F": round(wald_u_F,4),     "p": round(wald_u_p,4),     "confirmed": int(asym_usd)},
    {"test": "H0_vixpos_eq_vixneg",     "F": round(wald_v_F,4),     "p": round(wald_v_p,4),     "confirmed": int(asym_vix)},
]
pd.DataFrame(csv_rows).to_csv("asymmetry_results.csv", index=False)
pd.DataFrame(wald_rows).to_csv("asymmetry_wald_tests.csv", index=False)
print("  → asymmetry_results.csv")
print("  → asymmetry_wald_tests.csv")

print("\n" + "=" * 76)
print("STEP 5.3 COMPLETE")
print("=" * 76)
