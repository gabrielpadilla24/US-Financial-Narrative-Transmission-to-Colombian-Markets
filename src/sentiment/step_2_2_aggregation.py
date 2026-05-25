"""
Step 2.2 — Daily Sentiment Aggregation
Thesis: US Financial Narrative Transmission to Colombian Markets
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

BASE = Path("/Users/gabrielpadilla/Desktop/Tesis")
NLP  = BASE / "NLP Data"
OUT  = BASE / "Data Clean & Preprocessing"
OUT.mkdir(parents=True, exist_ok=True)

REPORT_LINES = []

def log(msg=""):
    print(msg)
    REPORT_LINES.append(str(msg))

log("=" * 72)
log("STEP 2.2 — DAILY SENTIMENT AGGREGATION")
log("=" * 72)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD RAW DATA
# ─────────────────────────────────────────────────────────────────────────────
log("\n[LOAD] Reading source files...")

news  = pd.read_csv(NLP / "finbert_news_scores.csv",  parse_dates=["date"])
fomc  = pd.read_csv(NLP / "finbert_fomc_scores.csv",  parse_dates=["release_date", "event_date"])
cal   = pd.read_csv(NLP / "calendar_master.csv",       parse_dates=["date"])

log(f"  finbert_news_scores : {len(news):,} rows  | date range: {news['date'].min().date()} → {news['date'].max().date()}")
log(f"  finbert_fomc_scores : {len(fomc):,} rows  | release_date range: {fomc['release_date'].min().date()} → {fomc['release_date'].max().date()}")
log(f"  calendar_master     : {len(cal):,} rows  | date range: {cal['date'].min().date()} → {cal['date'].max().date()}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — GUARDIAN DAILY AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────
log("\n" + "─" * 72)
log("TASK 1 — GUARDIAN DAILY AGGREGATION")
log("─" * 72)

g = news.groupby("date")

guardian_daily = pd.DataFrame({
    "sent_mean"       : g["sentiment_net"].mean(),
    "sent_std"        : g["sentiment_net"].std(ddof=1),
    "sent_net_median" : g["sentiment_net"].median(),
    "sent_neg_ratio"  : g["dominant_label"].apply(lambda x: (x == "negative").mean()),
    "sent_pos_ratio"  : g["dominant_label"].apply(lambda x: (x == "positive").mean()),
    "n_articles"      : g["sentiment_net"].count(),
    "sent_pos_mean"   : g["positive"].mean(),
    "sent_neg_mean"   : g["negative"].mean(),
    "sent_neu_mean"   : g["neutral"].mean(),
}).reset_index()

# Shock dummy
p90 = guardian_daily["sent_neg_ratio"].quantile(0.90)
guardian_daily["sent_shock_dummy"]     = (guardian_daily["sent_neg_ratio"] > p90).astype(int)
guardian_daily["sent_shock_intensity"] = guardian_daily["sent_neg_ratio"] - guardian_daily["sent_neg_ratio"].mean()

log(f"\n  90th percentile threshold (sent_neg_ratio): {p90:.4f}")
log(f"  Shock days (sent_shock_dummy == 1)         : {guardian_daily['sent_shock_dummy'].sum()}")
log(f"  Date range covered                         : {guardian_daily['date'].min().date()} → {guardian_daily['date'].max().date()}")
log(f"  Total daily rows                           : {len(guardian_daily):,}")

log("\n  10 MOST NEGATIVE GUARDIAN DAYS (lowest sent_mean):")
log(f"  {'Date':<14} {'sent_mean':>10} {'sent_neg_ratio':>15} {'n_articles':>11}")
log(f"  {'─'*14} {'─'*10} {'─'*15} {'─'*11}")
top10_neg = guardian_daily.nsmallest(10, "sent_mean")[["date","sent_mean","sent_neg_ratio","n_articles"]]
for _, row in top10_neg.iterrows():
    log(f"  {str(row['date'].date()):<14} {row['sent_mean']:>10.4f} {row['sent_neg_ratio']:>15.4f} {int(row['n_articles']):>11}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — FOMC DAILY AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────
log("\n" + "─" * 72)
log("TASK 2 — FOMC DAILY AGGREGATION")
log("─" * 72)

# 2a. Document level
log("\n  2a. Document-level aggregation (paragraphs → one row per doc)...")

fg = fomc.groupby("doc_id")

fomc_doc = pd.DataFrame({
    "fomc_doc_sent_mean"  : fg["sentiment_net"].mean(),
    "fomc_doc_sent_neg"   : fg["dominant_label"].apply(lambda x: (x == "negative").mean()),
    "fomc_doc_hawkish"    : fg["dominant_label"].apply(lambda x: (x == "negative").mean()),
    "fomc_n_paragraphs"   : fg["sentiment_net"].count(),
}).reset_index()

# Attach metadata (take first value per doc — these are constant within a doc)
meta_cols = ["doc_id", "release_date", "event_date", "doc_type", "rate_decision"]
doc_meta  = fomc[meta_cols].drop_duplicates("doc_id")
fomc_doc  = fomc_doc.merge(doc_meta, on="doc_id", how="left")

# is_statement flag
fomc_doc["is_statement"] = (fomc_doc["doc_type"].str.lower() == "statement").astype(int)

log(f"  Documents aggregated : {len(fomc_doc)}")
log(f"  Statements           : {fomc_doc['is_statement'].sum()}")
log(f"  Minutes              : {(fomc_doc['is_statement'] == 0).sum()}")

# 2b. Daily level — build a date-indexed frame from calendar
log("\n  2b. Daily-level FOMC frame (aligned to calendar_master dates)...")

fomc_daily = cal[["date"]].copy()

# Aggregate to release_date level in case multiple docs released same day
fomc_doc_by_date = fomc_doc.groupby("release_date").apply(
    lambda df: pd.Series({
        "fomc_doc_sent_mean"  : df["fomc_doc_sent_mean"].mean(),
        "fomc_doc_sent_neg"   : df["fomc_doc_sent_neg"].mean(),
        "fomc_doc_hawkish"    : df["fomc_doc_hawkish"].mean(),
        "fomc_n_paragraphs"   : df["fomc_n_paragraphs"].sum(),
        "fomc_stmt_sent"      : df.loc[df["is_statement"] == 1, "fomc_doc_sent_mean"].mean()
                                if (df["is_statement"] == 1).any() else np.nan,
        "fomc_min_sent"       : df.loc[df["is_statement"] == 0, "fomc_doc_sent_mean"].mean()
                                if (df["is_statement"] == 0).any() else np.nan,
        "fomc_release_day"    : 1,
    })
).reset_index()

fomc_daily = fomc_daily.merge(fomc_doc_by_date, left_on="date", right_on="release_date", how="left")
fomc_daily = fomc_daily.drop(columns=["release_date"], errors="ignore")

# On non-FOMC days: fomc_doc_hawkish = 0, fomc_doc_sent_mean = NaN (already NaN)
fomc_daily["fomc_doc_hawkish"]   = fomc_daily["fomc_doc_hawkish"].fillna(0)
fomc_daily["fomc_release_day"]   = fomc_daily["fomc_release_day"].fillna(0).astype(int)

log(f"  FOMC release days in calendar : {fomc_daily['fomc_release_day'].sum()}")
log(f"  Statement release days        : {fomc_daily['fomc_stmt_sent'].notna().sum()}")
log(f"  Minutes release days          : {fomc_daily['fomc_min_sent'].notna().sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — MERGE ONTO CALENDAR MASTER
# ─────────────────────────────────────────────────────────────────────────────
log("\n" + "─" * 72)
log("TASK 3 — MERGE ONTO CALENDAR MASTER")
log("─" * 72)

master = cal.copy()
master = master.merge(guardian_daily, on="date", how="left")
master = master.merge(fomc_daily.drop(columns=["date"]).assign(date=fomc_daily["date"]),
                      on="date", how="left")

# Forward-fill Guardian columns where missing (trading day with no articles)
guardian_ffill_cols = ["sent_mean", "sent_neg_ratio"]
news_gap_mask       = master["sent_mean"].isna()
master["news_gap"]  = news_gap_mask.astype(int)

master[guardian_ffill_cols] = master[guardian_ffill_cols].ffill()

news_gap_count = master["news_gap"].sum()
log(f"\n  Trading days forward-filled (news_gap = 1) : {news_gap_count}")
log(f"  (These are calendar days with no Guardian articles)")

if news_gap_count > 0:
    gap_dates = master.loc[master["news_gap"] == 1, "date"].dt.date.tolist()
    log(f"  Gap dates: {gap_dates[:20]}{'...' if len(gap_dates)>20 else ''}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 4 — FINAL NaN AUDIT
# ─────────────────────────────────────────────────────────────────────────────
log("\n" + "─" * 72)
log("TASK 4 — FINAL NaN AUDIT")
log("─" * 72)

sentiment_cols = [
    "sent_mean", "sent_std", "sent_net_median",
    "sent_neg_ratio", "sent_pos_ratio",
    "n_articles", "sent_pos_mean", "sent_neg_mean", "sent_neu_mean",
    "sent_shock_dummy", "sent_shock_intensity",
    "fomc_doc_sent_mean", "fomc_doc_sent_neg", "fomc_doc_hawkish",
    "fomc_n_paragraphs", "fomc_stmt_sent", "fomc_min_sent",
    "fomc_release_day", "news_gap",
]

ACCEPTABLE_NAN = {
    "fomc_stmt_sent"    : "NaN on non-statement days (expected)",
    "fomc_min_sent"     : "NaN on non-minutes days (expected)",
    "fomc_doc_sent_mean": "NaN on non-FOMC days (expected)",
    "fomc_doc_sent_neg" : "NaN on non-FOMC days (expected)",
    "fomc_n_paragraphs" : "NaN on non-FOMC days (expected)",
    "sent_std"          : "NaN on single-article days (expected)",
}

log(f"\n  {'Column':<28} {'NaN count':>10} {'NaN %':>8}  Status")
log(f"  {'─'*28} {'─'*10} {'─'*8}  {'─'*30}")

for col in sentiment_cols:
    if col not in master.columns:
        log(f"  {col:<28} {'MISSING':>10}   —       *** WARNING: column not found ***")
        continue
    n_nan = master[col].isna().sum()
    pct   = 100 * n_nan / len(master)
    if n_nan == 0:
        status = "OK"
    elif col in ACCEPTABLE_NAN:
        status = ACCEPTABLE_NAN[col]
    else:
        status = f"*** WARNING: unexpected NaN ({n_nan}) ***"
    log(f"  {col:<28} {n_nan:>10,} {pct:>7.1f}%  {status}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 5 — OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
log("\n" + "─" * 72)
log("TASK 5 — OUTPUTS")
log("─" * 72)

out_csv = OUT / "master_sentiment_daily.csv"
master.to_csv(out_csv, index=False)
log(f"\n  Saved: {out_csv}")
log(f"  Rows  : {len(master):,}")
log(f"  Cols  : {len(master.columns)}")

# Summary stats
log("\n  SUMMARY STATS — GUARDIAN DAILY SENTIMENT:")
log(f"  sent_mean  : min={master['sent_mean'].min():.4f}  mean={master['sent_mean'].mean():.4f}  max={master['sent_mean'].max():.4f}")
log(f"  sent_neg_ratio : min={master['sent_neg_ratio'].min():.4f}  mean={master['sent_neg_ratio'].mean():.4f}  max={master['sent_neg_ratio'].max():.4f}")
log(f"  n_articles : min={master['n_articles'].min()}  mean={master['n_articles'].mean():.1f}  max={master['n_articles'].max()}")

log("\n  SUMMARY STATS — FOMC DAILY:")
log(f"  fomc_doc_sent_mean (FOMC days): mean={master.loc[master['fomc_release_day']==1,'fomc_doc_sent_mean'].mean():.4f}")
log(f"  fomc_doc_hawkish   (FOMC days): mean={master.loc[master['fomc_release_day']==1,'fomc_doc_hawkish'].mean():.4f}")

log("\n  10 MOST NEGATIVE GUARDIAN DAYS (verification):")
log(f"  {'Date':<14} {'sent_mean':>10} {'sent_neg_ratio':>15} {'n_articles':>11}")
log(f"  {'─'*14} {'─'*10} {'─'*15} {'─'*11}")
for _, row in top10_neg.iterrows():
    log(f"  {str(row['date'].date()):<14} {row['sent_mean']:>10.4f} {row['sent_neg_ratio']:>15.4f} {int(row['n_articles']):>11}")

log("\n" + "=" * 72)
log("STEP 2.2 COMPLETE")
log("=" * 72)

# ─── Write report ────────────────────────────────────────────────────────────
report_path = OUT / "step_2_2_aggregation_report.txt"
with open(report_path, "w") as f:
    f.write("\n".join(REPORT_LINES))
log(f"\n  Report saved: {report_path}")
