"""
Step 4.4 — Formal Event Study
Thesis: US Financial Narrative Transmission to Colombian Markets

Compute abnormal returns and CARs around 5 major events.
Compare US vs Colombia reactions — asymmetric amplification hypothesis.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy import stats
import statsmodels.api as sm

DATA_PATH = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/master_dataset_final.csv"
OUT_DIR   = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/"

SEP  = "=" * 76
SEP2 = "─" * 76

# ─────────────────────────────────────────────────────────────
# TASK 1 — DEFINE EVENTS
# ─────────────────────────────────────────────────────────────
EVENTS = [
    {"name": "COVID Crash",       "label": "E1", "t0": "2020-03-09"},
    {"name": "Ukraine Invasion",  "label": "E2", "t0": "2022-02-24"},
    {"name": "SVB Collapse",      "label": "E3", "t0": "2023-03-10"},
    {"name": "Fed Pivot Signal",  "label": "E4", "t0": "2022-11-10"},
    {"name": "Tariff Shock",      "label": "E5", "t0": "2025-04-03"},
]

EST_START = -120   # start of estimation window (relative trading days)
EST_END   = -11    # end of estimation window
EV_START  = -5     # start of event window
EV_END    = +10    # end of event window

# CAR sub-windows to report
CAR_WINDOWS = [
    ("pre-event",    -5,  -1),
    ("event day",     0,   0),
    ("short react",   0,  +5),
    ("full react",    0, +10),
    ("full window",  -5, +10),
]

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Use only trading days present in the data
# Build a trading-day index
trading_dates = df["date"].values
N_total = len(df)

def get_td_index(date_str):
    """Return integer position of date_str (or nearest trading day after)."""
    target = pd.Timestamp(date_str)
    # find exact or first trading day >= target
    mask = df["date"] >= target
    if mask.any():
        return df.index[mask][0]
    raise ValueError(f"No trading day found on or after {date_str}")

print(SEP)
print("STEP 4.4 — FORMAL EVENT STUDY")
print(SEP)
print(f"N total trading days: {N_total}")
print(f"Estimation window: [{EST_START}, {EST_END}] trading days")
print(f"Event window:      [{EV_START}, {EV_END}] trading days\n")

# ─────────────────────────────────────────────────────────────
# TASK 2 — EXPECTED RETURN MODELS
# ─────────────────────────────────────────────────────────────
def estimate_expected_returns(df, t0_idx,
                               est_start=EST_START, est_end=EST_END):
    """
    Fit three market models over the estimation window.

    Returns dict with keys: 'sp500', 'colcap', 'usdcop'
    Each value: dict with 'alpha', 'beta', 'sigma_ar', 'model_name'
    """
    est_s = t0_idx + est_start
    est_e = t0_idx + est_end + 1   # +1 for slice inclusive

    if est_s < 0:
        print(f"  WARNING: estimation window starts before dataset for t0={t0_idx}")
        est_s = 0

    window = df.iloc[est_s:est_e].copy()
    results = {}

    # ── sp500: intercept-only (mean model) ─────────────────
    sp_ret = window["sp500_ret"].dropna()
    mu_sp  = sp_ret.mean()
    sig_sp = sp_ret.std()
    results["sp500"] = {
        "alpha": mu_sp, "beta": 0.0,
        "sigma_ar": sig_sp,
        "model": "mean model",
        "n_est": len(sp_ret),
    }

    # ── colcap: market model (colcap = α + β·sp500) ─────────
    col_data = window[["colcap_ret", "sp500_ret"]].dropna()
    if len(col_data) >= 20:
        X = sm.add_constant(col_data["sp500_ret"])
        fit = sm.OLS(col_data["colcap_ret"], X).fit()
        alpha_c = fit.params["const"]
        beta_c  = fit.params["sp500_ret"]
        resid_c = fit.resid
        sig_c   = resid_c.std()
    else:
        alpha_c = col_data["colcap_ret"].mean()
        beta_c  = 0.0
        sig_c   = col_data["colcap_ret"].std()
    results["colcap"] = {
        "alpha": alpha_c, "beta": beta_c,
        "sigma_ar": sig_c,
        "model": f"market model (β={beta_c:.4f})",
        "n_est": len(col_data),
    }

    # ── usdcop: dollar model (usdcop = α + β·dxy_ret) ───────
    usd_data = window[["usdcop_ret", "dxy_ret"]].dropna()
    if len(usd_data) >= 20:
        X = sm.add_constant(usd_data["dxy_ret"])
        fit = sm.OLS(usd_data["usdcop_ret"], X).fit()
        alpha_u = fit.params["const"]
        beta_u  = fit.params["dxy_ret"]
        sig_u   = fit.resid.std()
    else:
        alpha_u = usd_data["usdcop_ret"].mean()
        beta_u  = 0.0
        sig_u   = usd_data["usdcop_ret"].std()
    results["usdcop"] = {
        "alpha": alpha_u, "beta": beta_u,
        "sigma_ar": sig_u,
        "model": f"dollar model (β={beta_u:.4f})",
        "n_est": len(usd_data),
    }

    return results


def expected_return(models, series_name, x_val):
    """Compute E[Rt] from model."""
    m = models[series_name]
    return m["alpha"] + m["beta"] * x_val


# ─────────────────────────────────────────────────────────────
# TASK 3+4 — COMPUTE AR, CAR, AND SIGNIFICANCE
# ─────────────────────────────────────────────────────────────
def compute_event_ars(df, t0_idx, models, ev_start=EV_START, ev_end=EV_END):
    """
    Compute AR for each day in event window for sp500, colcap, usdcop.
    Returns DataFrame with columns: day, date, sp500_AR, colcap_AR, usdcop_AR,
            sp500_ret, colcap_ret, usdcop_ret, sent_mean, sent_neg_ratio, sent_shock
    """
    rows = []
    for day in range(ev_start, ev_end + 1):
        idx = t0_idx + day
        if idx < 0 or idx >= N_total:
            continue
        row = df.iloc[idx]

        # Expected returns using conditioning variable
        # sp500: mean model (β=0, so x_val irrelevant)
        # colcap: market model conditioned on sp500
        # usdcop: dollar model conditioned on dxy_ret
        sp_act  = row["sp500_ret"]
        col_act = row["colcap_ret"]
        usd_act = row["usdcop_ret"]
        dxy_act = row["dxy_ret"]

        e_sp  = expected_return(models, "sp500",  sp_act)     # mean model
        e_col = expected_return(models, "colcap", sp_act)     # market model
        e_usd = expected_return(models, "usdcop", dxy_act)    # dollar model

        ar_sp  = (sp_act  - e_sp)  if pd.notna(sp_act)  else np.nan
        ar_col = (col_act - e_col) if pd.notna(col_act) else np.nan
        ar_usd = (usd_act - e_usd) if pd.notna(usd_act) else np.nan

        rows.append({
            "day"          : day,
            "date"         : row["date"],
            "sp500_ret"    : sp_act,
            "colcap_ret"   : col_act,
            "usdcop_ret"   : usd_act,
            "sp500_AR"     : ar_sp,
            "colcap_AR"    : ar_col,
            "usdcop_AR"    : ar_usd,
            "sent_mean"    : row["sent_mean"],
            "sent_neg_ratio": row["sent_neg_ratio"],
            "sent_shock"   : row.get("sent_shock_dummy", np.nan),
        })
    return pd.DataFrame(rows)


def compute_car(ar_df, series, day_start, day_end):
    """Compute CAR[day_start, day_end] for given series."""
    mask = (ar_df["day"] >= day_start) & (ar_df["day"] <= day_end)
    ar_col = f"{series}_AR"
    vals = ar_df.loc[mask, ar_col].dropna()
    car  = vals.sum()
    n    = len(vals)
    return car, n


def car_ttest(car, n, sigma_ar):
    """t = CAR / (σ_AR × √n)"""
    if n == 0 or sigma_ar == 0 or np.isnan(sigma_ar):
        return np.nan, np.nan
    se  = sigma_ar * np.sqrt(n)
    t   = car / se
    pv  = 2 * (1 - stats.t.cdf(abs(t), df=max(n - 1, 1)))
    return t, pv


# ─────────────────────────────────────────────────────────────
# MAIN LOOP — PROCESS EACH EVENT
# ─────────────────────────────────────────────────────────────
all_ar_rows   = []   # one row per event × day × series
all_car_rows  = []   # one row per event × window × series
all_sent_rows = []   # sentiment during events
amp_rows      = []   # amplification table

print(SEP2)
print("ESTIMATION MODEL PARAMETERS")
print(SEP2)

for ev in EVENTS:
    t0_idx   = get_td_index(ev["t0"])
    t0_date  = df.iloc[t0_idx]["date"]
    models   = estimate_expected_returns(df, t0_idx)

    print(f"\n  {ev['label']}: {ev['name']} (t0={t0_date.date()}  idx={t0_idx})")
    print(f"    Estimation window: [{df.iloc[max(0,t0_idx+EST_START)]['date'].date()}"
          f"  →  {df.iloc[t0_idx+EST_END]['date'].date()}]"
          f"  (N≈{models['sp500']['n_est']} obs)")
    for s, m in models.items():
        print(f"    {s:<8}: α={m['alpha']:>8.5f}  β={m['beta']:>7.4f}  "
              f"σ_AR={m['sigma_ar']:>7.5f}  model={m['model']}")

print(f"\n{SEP}")
print("TASK 3 — ABNORMAL RETURNS BY EVENT")
print(SEP)

for ev in EVENTS:
    t0_idx  = get_td_index(ev["t0"])
    t0_date = df.iloc[t0_idx]["date"]
    models  = estimate_expected_returns(df, t0_idx)
    ar_df   = compute_event_ars(df, t0_idx, models)

    ev["t0_idx"]  = t0_idx
    ev["t0_date"] = t0_date
    ev["models"]  = models
    ev["ar_df"]   = ar_df

    print(f"\n{'─'*76}")
    print(f"  {ev['label']}: {ev['name']}  (t0 = {t0_date.date()})")
    print(f"{'─'*76}")
    print(f"  {'Day':>4}  {'Date':<12}  "
          f"{'sp500_ret':>10} {'sp500_AR':>10}  "
          f"{'colcap_ret':>10} {'colcap_AR':>10}  "
          f"{'sent_mean':>9}  {'sent_neg':>8}")
    print(f"  {'─'*72}")

    for _, row in ar_df.iterrows():
        marker = " ← t=0" if row["day"] == 0 else ""
        print(f"  {int(row['day']):>4}  {str(row['date'].date()):<12}  "
              f"{row['sp500_ret']:>10.4%} {row['sp500_AR']:>10.4%}  "
              f"{row['colcap_ret']:>10.4%} {row['colcap_AR']:>10.4%}  "
              f"{row['sent_mean']:>9.4f}  {row['sent_neg_ratio']:>8.4f}{marker}")

        # collect for output CSV
        for series in ["sp500", "colcap", "usdcop"]:
            all_ar_rows.append({
                "event_label": ev["label"],
                "event_name" : ev["name"],
                "t0"         : ev["t0"],
                "day"        : int(row["day"]),
                "date"       : row["date"].date(),
                "series"     : series,
                "ret"        : row.get(f"{series}_ret", np.nan),
                "AR"         : row.get(f"{series}_AR",  np.nan),
                "sent_mean"  : row["sent_mean"],
                "sent_neg_ratio": row["sent_neg_ratio"],
            })

print(f"\n{SEP}")
print("TASK 4 — CAR AND STATISTICAL SIGNIFICANCE")
print(SEP)

for ev in EVENTS:
    models = ev["models"]
    ar_df  = ev["ar_df"]
    t0_date = ev["t0_date"]

    print(f"\n  {ev['label']}: {ev['name']}  (t0 = {t0_date.date()})")
    print(f"  {'Window':<16} {'Series':<10} {'CAR':>9} {'N':>3} "
          f"{'t-stat':>8} {'p':>7}  sig")
    print(f"  {'─'*62}")

    for wname, ws, we in CAR_WINDOWS:
        for series in ["sp500", "colcap", "usdcop"]:
            car, n    = compute_car(ar_df, series, ws, we)
            sigma_ar  = models[series]["sigma_ar"]
            t, pv     = car_ttest(car, n, sigma_ar)
            sig = "***" if (pv < 0.01 and pd.notna(pv)) else \
                  ("**" if (pv < 0.05 and pd.notna(pv)) else \
                  ("*"  if (pv < 0.10 and pd.notna(pv)) else ""))
            pvstr = f"{pv:.4f}" if pd.notna(pv) else "  n/a"
            tstr  = f"{t:.3f}"  if pd.notna(t)  else "  n/a"
            print(f"  {wname:<16} {series:<10} {car:>9.4%} {n:>3} "
                  f"{tstr:>8} {pvstr:>7}  {sig}")

            all_car_rows.append({
                "event_label": ev["label"],
                "event_name" : ev["name"],
                "t0"         : ev["t0"],
                "window"     : wname,
                "ws"         : ws,
                "we"         : we,
                "series"     : series,
                "CAR"        : round(car, 6),
                "N"          : n,
                "t_stat"     : round(t,   4) if pd.notna(t)  else np.nan,
                "p_value"    : round(pv,  4) if pd.notna(pv) else np.nan,
                "sig"        : sig,
            })
        print()

# ─────────────────────────────────────────────────────────────
# TASK 5 — SENTIMENT DURING EVENTS
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 5 — SENTIMENT DURING EVENTS")
print(SEP)

print(f"\n  {'Event':<20} {'pre_sent':>10} {'ev_sent':>9} {'ev_neg':>8} "
      f"{'shock_cnt':>9}  {'colcap_CAR05':>12}")
print(f"  {'─'*72}")

pre_sents   = []
colcap_cars = []

for ev in EVENTS:
    ar_df = ev["ar_df"]

    # Pre-event: [-5, -1]
    pre = ar_df[ar_df["day"].between(-5, -1)]
    ev_w = ar_df[ar_df["day"].between(0, 5)]

    pre_sent  = pre["sent_mean"].mean()
    ev_sent   = ev_w["sent_mean"].mean()
    ev_neg    = ev_w["sent_neg_ratio"].mean()
    shock_cnt = ev_w["sent_shock"].sum()

    car_col05, _ = compute_car(ar_df, "colcap", 0, 5)

    pre_sents.append(pre_sent)
    colcap_cars.append(car_col05)

    print(f"  {ev['label']+' '+ev['name']:<20} {pre_sent:>10.4f} "
          f"{ev_sent:>9.4f} {ev_neg:>8.4f} {int(shock_cnt):>9}  {car_col05:>12.4%}")

    all_sent_rows.append({
        "event_label" : ev["label"],
        "event_name"  : ev["name"],
        "t0"          : ev["t0"],
        "pre_sent_mean"     : round(pre_sent,  6),
        "ev_sent_mean"      : round(ev_sent,   6),
        "ev_neg_ratio"      : round(ev_neg,    6),
        "shock_count_0to5"  : int(shock_cnt),
        "colcap_CAR_0to5"   : round(car_col05, 6),
    })

# Correlation: pre-event sentiment vs colcap CAR[0,5]
if len(pre_sents) >= 3:
    r, p = stats.pearsonr(pre_sents, colcap_cars)
    print(f"\n  Correlation: pre-event sent_mean[-5,-1] vs colcap CAR[0,+5]")
    print(f"    r = {r:.4f}  p = {p:.4f}  (N=5 events)")
    if r > 0:
        print(f"    → More negative pre-event sentiment associated with MORE negative CAR")
    else:
        print(f"    → More negative pre-event sentiment associated with LESS negative CAR (unexpected)")

# ─────────────────────────────────────────────────────────────
# TASK 6 — US vs COLOMBIA COMPARISON TABLE
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 6 — US vs COLOMBIA: AMPLIFICATION RATIO TABLE")
print(SEP)

focus_windows = [
    ("event day",  0,  0),
    ("short react", 0, 5),
    ("full react",  0, 10),
]

print(f"\n  {'Event':<22} {'Window':<13} "
      f"{'SP500_CAR':>10} {'t':>7}  "
      f"{'COLCAP_CAR':>11} {'t':>7}  "
      f"{'USDCOP_CAR':>11} {'t':>7}  "
      f"{'Amp(C/S)':>9}")
print(f"  {'─'*100}")

for ev in EVENTS:
    models = ev["models"]
    ar_df  = ev["ar_df"]
    first  = True

    for wname, ws, we in focus_windows:
        sp_car,  sp_n  = compute_car(ar_df, "sp500",  ws, we)
        col_car, col_n = compute_car(ar_df, "colcap", ws, we)
        usd_car, usd_n = compute_car(ar_df, "usdcop", ws, we)

        sp_t,  sp_p  = car_ttest(sp_car,  sp_n,  models["sp500"]["sigma_ar"])
        col_t, col_p = car_ttest(col_car, col_n, models["colcap"]["sigma_ar"])
        usd_t, usd_p = car_ttest(usd_car, usd_n, models["usdcop"]["sigma_ar"])

        # Amplification ratio
        if abs(sp_car) > 1e-8:
            amp = col_car / sp_car
            amp_str = f"{amp:>9.2f}x"
        else:
            amp     = np.nan
            amp_str = f"{'n/a':>9}"

        # significance markers
        def sig_m(pv):
            if pd.isna(pv): return ""
            return "***" if pv<0.01 else ("**" if pv<0.05 else ("*" if pv<0.10 else ""))

        ev_label = (f"{ev['label']} {ev['name']}"[:22] if first else " "*22)
        first    = False

        print(f"  {ev_label:<22} {wname:<13} "
              f"{sp_car:>10.2%} {sp_t:>6.2f}{sig_m(sp_p):<1}  "
              f"{col_car:>11.2%} {col_t:>6.2f}{sig_m(col_p):<1}  "
              f"{usd_car:>11.2%} {usd_t:>6.2f}{sig_m(usd_p):<1}  "
              f"{amp_str}")

        amp_rows.append({
            "event_label"   : ev["label"],
            "event_name"    : ev["name"],
            "t0"            : ev["t0"],
            "window"        : wname,
            "sp500_CAR"     : round(sp_car,  6),
            "sp500_t"       : round(sp_t,    4) if pd.notna(sp_t)  else np.nan,
            "sp500_p"       : round(sp_p,    4) if pd.notna(sp_p)  else np.nan,
            "colcap_CAR"    : round(col_car, 6),
            "colcap_t"      : round(col_t,   4) if pd.notna(col_t) else np.nan,
            "colcap_p"      : round(col_p,   4) if pd.notna(col_p) else np.nan,
            "usdcop_CAR"    : round(usd_car, 6),
            "usdcop_t"      : round(usd_t,   4) if pd.notna(usd_t) else np.nan,
            "usdcop_p"      : round(usd_p,   4) if pd.notna(usd_p) else np.nan,
            "amplification" : round(amp,     4) if pd.notna(amp)   else np.nan,
        })
    print()

# ─────────────────────────────────────────────────────────────
# HIGHLIGHTS
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("HIGHLIGHTS")
print(SEP)

amp_df = pd.DataFrame(amp_rows)
car_df = pd.DataFrame(all_car_rows)

print("\n  1. EVENTS WHERE COLOMBIA CAR SIGNIFICANTLY > US CAR")
print(f"     (amplification ratio > 1 OR opposite sign → ratio < 0)")
print(f"  {'─'*70}")
for ev in EVENTS:
    for wname, ws, we in [("short react", 0, 5), ("full react", 0, 10)]:
        row = amp_df[(amp_df["event_label"]==ev["label"]) &
                     (amp_df["window"]==wname)]
        if row.empty: continue
        row = row.iloc[0]
        amp = row["amplification"]
        col_p = row["colcap_p"]
        sp_p  = row["sp500_p"]
        if pd.notna(amp) and (abs(amp) > 1.5 or amp < 0):
            note = "AMPLIFIED" if amp > 1 else ("OPPOSITE SIGN" if amp < 0 else "DAMPENED")
            print(f"  {ev['label']} {ev['name']:<20} [{wname:<12}]  "
                  f"amp={amp:>6.2f}x  "
                  f"col_p={col_p:.3f}  sp_p={sp_p:.3f}  → {note}")

print("\n  2. SENTIMENT PRE-LOADING: avg sent_mean[-5,-1] vs event severity")
print(f"  {'─'*70}")
for i, ev in enumerate(EVENTS):
    ar_df = ev["ar_df"]
    pre   = ar_df[ar_df["day"].between(-5, -1)]["sent_mean"].mean()
    car0  = compute_car(ar_df, "sp500",  0, 0)[0]
    car5c = compute_car(ar_df, "colcap", 0, 5)[0]
    print(f"  {ev['label']} {ev['name']:<20}  "
          f"pre_sent={pre:.4f}  sp500_AR[0]={car0:.2%}  colcap_CAR[0,5]={car5c:.2%}")

print("\n  3. AMPLIFICATION RATIO SUMMARY (CAR[0,+5])")
print(f"  {'─'*70}")
print(f"  {'Event':<28} {'sp500_CAR':>10} {'colcap_CAR':>11} {'Amplif.':>9}")
print(f"  {'─'*62}")
for ev in EVENTS:
    row = amp_df[(amp_df["event_label"]==ev["label"]) &
                 (amp_df["window"]=="short react")]
    if row.empty: continue
    row = row.iloc[0]
    amp = row["amplification"]
    amp_str = f"{amp:>8.2f}x" if pd.notna(amp) else "     n/a"
    print(f"  {ev['label']+' '+ev['name']:<28} "
          f"{row['sp500_CAR']:>10.2%} {row['colcap_CAR']:>11.2%} {amp_str}")

# ─────────────────────────────────────────────────────────────
# TASK 7 — SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("TASK 7 — SAVING OUTPUTS")
print(SEP)

# event_study_results.csv
pd.DataFrame(all_ar_rows).to_csv(OUT_DIR + "event_study_results.csv", index=False)

# event_study_summary.csv (CAR + amplification)
amp_df.to_csv(OUT_DIR + "event_study_summary.csv", index=False)

# event_study_full_cars.csv
pd.DataFrame(all_car_rows).to_csv(OUT_DIR + "event_study_full_cars.csv", index=False)

# step_4_4_event_study_report.txt
with open(OUT_DIR + "step_4_4_event_study_report.txt", "w") as f:
    f.write("=" * 76 + "\n")
    f.write("STEP 4.4 — FORMAL EVENT STUDY REPORT\n")
    f.write("Thesis: US Financial Narrative Transmission to Colombian Markets\n")
    f.write("=" * 76 + "\n\n")

    f.write("EVENT DEFINITIONS\n")
    f.write("─" * 76 + "\n")
    for ev in EVENTS:
        f.write(f"  {ev['label']}: {ev['name']:<22} t0={ev['t0']}\n")

    f.write("\nESTIMATION MODELS\n")
    f.write("─" * 76 + "\n")
    for ev in EVENTS:
        f.write(f"\n  {ev['label']}: {ev['name']}\n")
        for s, m in ev["models"].items():
            f.write(f"    {s:<8}: α={m['alpha']:.5f}  β={m['beta']:.4f}  "
                    f"σ_AR={m['sigma_ar']:.5f}  {m['model']}\n")

    f.write("\n\nABNORMAL RETURNS — EVENT WINDOWS\n")
    f.write("─" * 76 + "\n")
    for ev in EVENTS:
        f.write(f"\n{ev['label']}: {ev['name']} (t0={ev['t0']})\n")
        f.write(f"  {'Day':>4}  {'Date':<12}  "
                f"{'sp500_AR':>10}  {'colcap_AR':>10}  {'sent_mean':>9}\n")
        f.write(f"  {'─'*55}\n")
        for _, row in ev["ar_df"].iterrows():
            f.write(f"  {int(row['day']):>4}  {str(row['date'].date()):<12}  "
                    f"{row['sp500_AR']:>10.4%}  {row['colcap_AR']:>10.4%}  "
                    f"{row['sent_mean']:>9.4f}\n")

    f.write("\n\nCAR SIGNIFICANCE TABLE\n")
    f.write("─" * 76 + "\n")
    for ev in EVENTS:
        f.write(f"\n{ev['label']}: {ev['name']}\n")
        f.write(f"  {'Window':<16} {'Series':<10} {'CAR':>9} {'t':>7} {'p':>7}  sig\n")
        f.write(f"  {'─'*55}\n")
        sub = car_df[car_df["event_label"] == ev["label"]]
        for _, row in sub.iterrows():
            f.write(f"  {row['window']:<16} {row['series']:<10} "
                    f"{row['CAR']:>9.4%} {str(row['t_stat']):>7} "
                    f"{str(row['p_value']):>7}  {row['sig']}\n")

    f.write("\n\nUS vs COLOMBIA AMPLIFICATION TABLE (CAR[0,+5])\n")
    f.write("─" * 76 + "\n")
    f.write(f"  {'Event':<28} {'sp500':>10} {'colcap':>11} {'usdcop':>11} {'Amp':>8}\n")
    f.write(f"  {'─'*72}\n")
    sr = amp_df[amp_df["window"] == "short react"]
    for _, row in sr.iterrows():
        amp = row["amplification"]
        amp_s = f"{amp:.2f}x" if pd.notna(amp) else "n/a"
        f.write(f"  {row['event_label']+' '+row['event_name']:<28} "
                f"{row['sp500_CAR']:>10.2%} "
                f"{row['colcap_CAR']:>11.2%} "
                f"{row['usdcop_CAR']:>11.2%} "
                f"{amp_s:>8}\n")

    f.write("\n\nSENTIMENT DURING EVENTS\n")
    f.write("─" * 76 + "\n")
    for s in all_sent_rows:
        f.write(f"  {s['event_label']} {s['event_name']:<22} "
                f"pre_sent={s['pre_sent_mean']:.4f}  "
                f"ev_sent={s['ev_sent_mean']:.4f}  "
                f"ev_neg={s['ev_neg_ratio']:.4f}  "
                f"shocks={s['shock_count_0to5']}  "
                f"colcap_CAR05={s['colcap_CAR_0to5']:.2%}\n")

print(f"  → {OUT_DIR}event_study_results.csv")
print(f"  → {OUT_DIR}event_study_summary.csv")
print(f"  → {OUT_DIR}event_study_full_cars.csv")
print(f"  → {OUT_DIR}step_4_4_event_study_report.txt")

# ── Plots ─────────────────────────────────────────────────────
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(15, 14))
    fig.suptitle("Event Study: Cumulative Abnormal Returns\n"
                 "SP500 vs ColCap vs USDCOP", fontsize=12, y=1.01)

    colors = {"sp500": "steelblue", "colcap": "darkorange", "usdcop": "green"}

    for ax_i, ev in enumerate(EVENTS):
        ax = axes[ax_i // 2, ax_i % 2]
        ar_df = ev["ar_df"]

        for series in ["sp500", "colcap", "usdcop"]:
            col = f"{series}_AR"
            valid = ar_df[["day", col]].dropna()
            if valid.empty:
                continue
            days = valid["day"].values
            # Cumulate from start of event window
            cum_ar = np.cumsum(valid[col].values)
            ax.plot(days, cum_ar * 100, color=colors[series],
                    lw=1.8, marker="o", ms=4, label=series.upper())

        ax.axvline(0, color="red", ls="--", lw=1, alpha=0.7)
        ax.axhline(0, color="black", ls="-", lw=0.5)
        ax.set_title(f"{ev['label']}: {ev['name']}\n(t0={ev['t0']})", fontsize=9)
        ax.set_xlabel("Trading days relative to event")
        ax.set_ylabel("Cumulative AR (%)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # 6th panel: amplification bar chart
    ax = axes[2, 1]
    sr = amp_df[amp_df["window"] == "short react"].copy()
    sr["ev_short"] = sr["event_label"] + " " + sr["event_name"].str[:12]
    sp_bars  = sr["sp500_CAR"].values  * 100
    col_bars = sr["colcap_CAR"].values * 100
    x        = np.arange(len(sr))
    w        = 0.35
    ax.bar(x - w/2, sp_bars,  w, color="steelblue",  alpha=0.8, label="SP500 CAR[0,5]%")
    ax.bar(x + w/2, col_bars, w, color="darkorange", alpha=0.8, label="ColCap CAR[0,5]%")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(sr["event_label"].values, fontsize=8)
    ax.set_ylabel("CAR[0,+5] (%)")
    ax.set_title("US vs Colombia: Short-Run CARs\n(CAR[0,+5])", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(OUT_DIR + "event_study_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {OUT_DIR}event_study_plots.png")
except Exception as e:
    print(f"  Plot skipped: {e}")

print(f"\n{SEP}")
print("STEP 4.4 COMPLETE")
print(SEP)
