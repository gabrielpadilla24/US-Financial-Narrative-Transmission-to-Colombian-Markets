"""
Step 1.5 -- Financial Calendar Alignment
Thesis: US Financial Narrative Transmission to Colombian Markets
Author: Gabriel Padilla

Inputs:
  US Markets Data/us_markets_daily.csv
  COL Markets Data/colombia_markets_daily.csv
  FOMC Dataset/fomc_clean.csv

Outputs:
  Data Clean & Preprocessing/calendar_master.csv
  Data Clean & Preprocessing/step_1_5_calendar_report.txt
"""

import csv
from datetime import datetime, timedelta
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────────────────
US_CSV   = "/Users/gabrielpadilla/Desktop/Tesis/US Markets Data/us_markets_daily.csv"
COL_CSV  = "/Users/gabrielpadilla/Desktop/Tesis/COL Markets Data/colombia_markets_daily.csv"
FOMC_CSV = "/Users/gabrielpadilla/Desktop/Tesis/FOMC Dataset/fomc_clean.csv"
OUT_CSV  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/calendar_master.csv"
OUT_RPT  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/step_1_5_calendar_report.txt"

DATE_START = datetime(2019, 1, 1)
DATE_END   = datetime(2025, 12, 31)

def parse_date(s):
    if not s:
        return None
    s = s.strip()[:10]
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return None

def fmt(d):
    return d.strftime("%Y-%m-%d") if d else ""

# ── Load US Markets ────────────────────────────────────────────────────────────
print("Loading US Markets ...")
us_rows = {}   # date_str -> row dict
us_cols = []
with open(US_CSV, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    us_cols = reader.fieldnames
    for row in reader:
        d = parse_date(row["date"])
        if d and DATE_START <= d <= DATE_END:
            us_rows[row["date"].strip()[:10]] = row

print(f"  US trading days (2019-2025): {len(us_rows):,}")

# ── Load Colombia Markets ──────────────────────────────────────────────────────
print("Loading Colombia Markets ...")
col_rows = {}
col_cols = []
with open(COL_CSV, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    col_cols = reader.fieldnames
    for row in reader:
        d = parse_date(row["date"])
        if d and DATE_START <= d <= DATE_END:
            col_rows[row["date"].strip()[:10]] = row

print(f"  Colombia trading days (2019-2025): {len(col_rows):,}")

# ── Load FOMC ─────────────────────────────────────────────────────────────────
print("Loading FOMC clean ...")
fomc_events = {}   # release_date -> {"fomc_flag":1, "fomc_is_statement":..., "fomc_rate_decision":...}
with open(FOMC_CSV, newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        rel = row.get("release_date", "").strip()[:10]
        d   = parse_date(rel)
        if not d or not (DATE_START <= d <= DATE_END):
            continue
        doc_type = row.get("doc_type", "").strip()
        is_stmt  = 1 if doc_type == "Statement" else 0
        rate_dec = row.get("rate_decision", "").strip() if is_stmt else ""

        if rel not in fomc_events:
            fomc_events[rel] = {
                "fomc_flag":          1,
                "fomc_is_statement":  is_stmt,
                "fomc_rate_decision": rate_dec,
            }
        else:
            # Same-day: Minutes + Statement overlap is possible; prefer Statement info
            if is_stmt:
                fomc_events[rel]["fomc_is_statement"]  = 1
                fomc_events[rel]["fomc_rate_decision"] = rate_dec

print(f"  FOMC release dates in scope: {len(fomc_events):,}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 -- CALENDAR GAP ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
us_dates  = set(us_rows.keys())
col_dates = set(col_rows.keys())

us_only  = sorted(us_dates - col_dates)    # US open, Colombia holiday
col_only = sorted(col_dates - us_dates)    # Colombia open, US closed
common   = sorted(us_dates & col_dates)

print(f"\nCalendar analysis:")
print(f"  US only (forward-fill Colombia) : {len(us_only):,}")
print(f"  COL only (drop)                 : {len(col_only):,}")
print(f"  Common trading days             : {len(common):,}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 -- ALIGNMENT
# ══════════════════════════════════════════════════════════════════════════════
# Colombia columns to forward-fill (levels, not returns)
COL_FILL_COLS = [
    "colcap_close", "usdcop_close", "co_10y_yield", "co_on_interbank"
]
# All Colombia columns (minus 'date')
COL_VALUE_COLS = [c for c in col_cols if c != "date"]

# Build an ordered list of all US dates (master spine)
master_dates = sorted(us_dates)

# We need a sorted Colombia array to forward-fill from
col_dates_sorted = sorted(col_dates)

def prev_col_row(target_date_str):
    """Return the most recent Colombia row on or before target_date_str."""
    # Binary-search style: find last col date <= target
    target = target_date_str
    result = None
    for d in col_dates_sorted:
        if d <= target:
            result = col_rows[d]
        else:
            break
    return result

# ── Build aligned Colombia lookup ──────────────────────────────────────────────
col_aligned  = {}   # date_str -> {col fields + co_holiday_fill}
n_ffill      = 0
n_col_dropped = len(col_only)

for ds in master_dates:
    if ds in col_rows:
        row = dict(col_rows[ds])
        row["co_holiday_fill"] = "0"
        col_aligned[ds] = row
    else:
        # Forward-fill from last known Colombia row
        prev = prev_col_row(ds)
        filled = {c: "" for c in COL_VALUE_COLS}
        filled["co_holiday_fill"] = "1"
        if prev:
            for fc in COL_FILL_COLS:
                filled[fc] = prev.get(fc, "")
            # Returns and vol are NaN on filled days (no actual trade)
        col_aligned[ds] = filled
        n_ffill += 1

# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 -- MERGE AND VALIDATE
# ══════════════════════════════════════════════════════════════════════════════
merged_rows = []
for ds in master_dates:
    row = {"date": ds}

    # US columns
    for col in us_cols:
        if col != "date":
            row[col] = us_rows[ds].get(col, "")

    # Colombia columns
    ca = col_aligned[ds]
    for col in COL_VALUE_COLS:
        row[col] = ca.get(col, "")
    row["co_holiday_fill"] = ca.get("co_holiday_fill", "0")

    # FOMC columns
    if ds in fomc_events:
        row["fomc_flag"]          = fomc_events[ds]["fomc_flag"]
        row["fomc_is_statement"]  = fomc_events[ds]["fomc_is_statement"]
        row["fomc_rate_decision"] = fomc_events[ds]["fomc_rate_decision"]
    else:
        row["fomc_flag"]          = 0
        row["fomc_is_statement"]  = 0
        row["fomc_rate_decision"] = ""

    merged_rows.append(row)

# Define output column order
OUTPUT_COLS = (
    ["date"]
    + [c for c in us_cols if c != "date"]
    + [c for c in COL_VALUE_COLS]
    + ["co_holiday_fill", "fomc_flag", "fomc_is_statement", "fomc_rate_decision"]
)

# Validation
date_set    = [r["date"] for r in merged_rows]
n_dupes     = len(date_set) - len(set(date_set))
n_final     = len(merged_rows)
first_date  = merged_rows[0]["date"]  if merged_rows else ""
last_date   = merged_rows[-1]["date"] if merged_rows else ""

# NaN counts (empty string = missing)
nan_counts  = defaultdict(int)
for row in merged_rows:
    for col in OUTPUT_COLS:
        if row.get(col, "") == "" or row.get(col, "") is None:
            nan_counts[col] += 1

n_holiday_fill = sum(1 for r in merged_rows if str(r.get("co_holiday_fill","")) == "1")
n_fomc_days    = sum(1 for r in merged_rows if str(r.get("fomc_flag","")) == "1")
n_stmt_days    = sum(1 for r in merged_rows if str(r.get("fomc_is_statement","")) == "1")

# FOMC rate decision distribution
rate_dist = defaultdict(int)
for r in merged_rows:
    rd = r.get("fomc_rate_decision","")
    if rd:
        rate_dist[rd] += 1

# Year distribution
year_dist = defaultdict(int)
for r in merged_rows:
    year_dist[r["date"][:4]] += 1

# ── Write output CSV ───────────────────────────────────────────────────────────
print(f"\nWriting calendar_master.csv ({n_final:,} rows) ...")
with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(merged_rows)

# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 -- REPORT
# ══════════════════════════════════════════════════════════════════════════════
lines = [
    "=" * 66,
    "  STEP 1.5 -- FINANCIAL CALENDAR ALIGNMENT REPORT",
    "=" * 66,
    "",
    "-- TASK 2: CALENDAR GAP ANALYSIS --------------------------------",
    f"  US trading days   (2019-2025) : {len(us_dates):>6,}",
    f"  COL trading days  (2019-2025) : {len(col_dates):>6,}",
    f"  Common trading days           : {len(common):>6,}",
    f"  US open, COL holiday          : {len(us_only):>6,}  (forward-filled)",
    f"  COL open, US closed           : {len(col_only):>6,}  (dropped)",
    "",
    f"  First 20 -- US open, COL holiday (forward-filled):",
]
for d in us_only[:20]:
    lines.append(f"    {d}")
if len(us_only) > 20:
    lines.append(f"    ... and {len(us_only)-20} more")

lines += [
    "",
    f"  First 20 -- COL open, US closed (dropped):",
]
for d in col_only[:20]:
    lines.append(f"    {d}")
if len(col_only) > 20:
    lines.append(f"    ... and {len(col_only)-20} more")

lines += [
    "",
    "-- TASK 3: ALIGNMENT STRATEGY -----------------------------------",
    f"  Forward-filled Colombia rows (co_holiday_fill=1) : {n_ffill:>5,}",
    f"  Columns forward-filled     : colcap_close, usdcop_close,",
    f"                               co_10y_yield, co_on_interbank",
    f"  Return/vol cols on filled days : left blank (no actual trade)",
    f"  COL-only rows dropped          : {n_col_dropped:>5,}",
    "",
    "-- TASK 4: MERGE VALIDATION -------------------------------------",
    f"  Master calendar rows (= US trading days) : {n_final:>6,}",
    f"  Duplicate dates                          : {n_dupes:>6,}",
    f"  Date range                               : {first_date} -> {last_date}",
    f"  co_holiday_fill = 1 rows                 : {n_holiday_fill:>6,}",
    f"  FOMC release days (fomc_flag=1)          : {n_fomc_days:>6,}",
    f"  Statement release days                   : {n_stmt_days:>6,}",
    "",
    "  FOMC rate decisions on merged calendar:",
]
for rd in ["hold","cut","hike","unknown"]:
    n = rate_dist.get(rd, 0)
    lines.append(f"    {rd:<10} : {n}")

lines += [
    "",
    "  NaN counts per column (empty = missing value):",
    f"  {'Column':<28} {'NaN count':>10}  {'% of rows':>10}",
]
for col in OUTPUT_COLS:
    n = nan_counts.get(col, 0)
    if n > 0:
        pct = n / n_final * 100
        lines.append(f"  {col:<28} {n:>10,}  {pct:>9.1f}%")

lines += [
    "",
    "-- YEAR DISTRIBUTION (master calendar) --------------------------",
    f"  {'Year':<6} {'Trading Days':>14}",
]
for yr in sorted(year_dist):
    lines.append(f"  {yr:<6} {year_dist[yr]:>14,}")

lines += [
    "",
    "-- OUTPUT COLUMNS -----------------------------------------------",
    "  US market variables (17):",
    "    sp500_close/ret/vol_30d, vix_close/change,",
    "    us2y/us10y yield+change, yield_spread_10y2y,",
    "    fedfunds, dxy_close/ret, tw_dollar_close/ret,",
    "    brent_close/ret",
    "  Colombia variables (10):",
    "    colcap_close/ret/vol_30d, usdcop_close/ret/vol_30d,",
    "    co_10y_yield/change, co_on_interbank/change",
    "  Calendar flags (4):",
    "    co_holiday_fill, fomc_flag,",
    "    fomc_is_statement, fomc_rate_decision",
    "",
    "-- OUTPUT FILES -------------------------------------------------",
    f"  calendar_master.csv          : {n_final:,} rows x {len(OUTPUT_COLS)} columns",
    f"  step_1_5_calendar_report.txt : this file",
    "",
    "-- NEXT STEP ----------------------------------------------------",
    "  Step 2.1: FinBERT sentiment scoring",
    "    Guardian corpus_clean.csv (17,716 articles) -> daily sentiment",
    "    FOMC fomc_paragraphs.csv  (6,134 paragraphs) -> daily sentiment",
    "    Merge sentiment scores onto calendar_master.csv by date",
    "",
    "=" * 66,
]

report_text = "\n".join(lines)
print("\n" + report_text)

with open(OUT_RPT, "w", encoding="utf-8") as fh:
    fh.write(report_text + "\n")

print(f"\ncalendar_master.csv          -> {OUT_CSV}")
print(f"step_1_5_calendar_report.txt -> {OUT_RPT}")
print(f"\nDone. Master calendar: {n_final:,} trading days, {len(OUTPUT_COLS)} columns.")
