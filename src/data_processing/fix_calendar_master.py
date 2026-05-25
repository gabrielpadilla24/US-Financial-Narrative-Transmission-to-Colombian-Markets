"""
Step 1.5 post-fix — fedfunds forward-fill + tw_dollar gap repair
Overwrites calendar_master.csv and updates step_1_5_calendar_report.txt
"""

import csv

csv.field_size_limit(10_000_000)

MASTER  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/calendar_master.csv"
OUT_RPT = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/step_1_5_calendar_report.txt"

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading calendar_master.csv ...")
rows = []
fieldnames = []
with open(MASTER, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    fieldnames = reader.fieldnames
    for row in reader:
        rows.append(row)

print(f"  Loaded {len(rows):,} rows, {len(fieldnames)} columns")

# ── Snapshot NaN counts before ─────────────────────────────────────────────────
def nan_count(rows, col):
    return sum(1 for r in rows if r.get(col, "") == "")

before = {
    "fedfunds":        nan_count(rows, "fedfunds"),
    "tw_dollar_close": nan_count(rows, "tw_dollar_close"),
    "tw_dollar_ret":   nan_count(rows, "tw_dollar_ret"),
}
print(f"\n  NaN BEFORE:")
print(f"    fedfunds        : {before['fedfunds']:,}")
print(f"    tw_dollar_close : {before['tw_dollar_close']:,}")
print(f"    tw_dollar_ret   : {before['tw_dollar_ret']:,}")

# ══════════════════════════════════════════════════════════════════════════════
# FIX 1 — fedfunds forward-fill
# ══════════════════════════════════════════════════════════════════════════════
print("\nFix 1: forward-filling fedfunds ...")
last_val = ""
for row in rows:
    if row["fedfunds"] != "":
        last_val = row["fedfunds"]
    elif last_val != "":
        row["fedfunds"] = last_val

nan_ff_after = nan_count(rows, "fedfunds")
print(f"  fedfunds NaN after fill: {nan_ff_after}")

# Print unique rate values with first/last appearance
rate_first = {}
rate_last  = {}
for row in rows:
    rv = row["fedfunds"]
    if rv == "":
        continue
    rv_f = round(float(rv), 4)
    ds   = row["date"]
    if rv_f not in rate_first:
        rate_first[rv_f] = ds
    rate_last[rv_f] = ds

print("\n  Unique fedfunds values (chronological):")
print(f"  {'Rate':>8}  {'First date':>12}  {'Last date':>12}")
for rate in sorted(rate_first, key=lambda r: rate_first[r]):
    print(f"  {rate:>8.4f}  {rate_first[rate]:>12}  {rate_last[rate]:>12}")

# ══════════════════════════════════════════════════════════════════════════════
# FIX 2 — tw_dollar_close forward-fill + recompute tw_dollar_ret
# ══════════════════════════════════════════════════════════════════════════════
print("\nFix 2: forward-filling tw_dollar_close ...")
last_val = ""
for row in rows:
    if row["tw_dollar_close"] != "":
        last_val = row["tw_dollar_close"]
    elif last_val != "":
        row["tw_dollar_close"] = last_val

nan_twd_after = nan_count(rows, "tw_dollar_close")
print(f"  tw_dollar_close NaN after fill: {nan_twd_after}")

# Recompute tw_dollar_ret = (close_t - close_t-1) / close_t-1
# Only on days where co_holiday_fill = 0 AND both prices exist
# (We still leave tw_dollar_ret blank on co_holiday_fill days?
#  No — tw_dollar is a US series, not affected by Colombian holidays.
#  Recompute for ALL rows where we have two consecutive close values.)
print("  Recomputing tw_dollar_ret ...")
prev_close = None
n_ret_computed = 0
n_ret_blanked  = 0
for row in rows:
    close_str = row["tw_dollar_close"]
    if close_str == "":
        row["tw_dollar_ret"] = ""
        prev_close = None
        n_ret_blanked += 1
        continue
    close = float(close_str)
    if prev_close is not None and prev_close != 0.0:
        row["tw_dollar_ret"] = str((close - prev_close) / prev_close)
        n_ret_computed += 1
    else:
        row["tw_dollar_ret"] = ""   # first row or gap after blank
        n_ret_blanked += 1
    prev_close = close

nan_ret_after = nan_count(rows, "tw_dollar_ret")
print(f"  tw_dollar_ret: {n_ret_computed:,} values recomputed, NaN after: {nan_ret_after}")

# ── Snapshot NaN counts after ──────────────────────────────────────────────────
after = {
    "fedfunds":        nan_count(rows, "fedfunds"),
    "tw_dollar_close": nan_count(rows, "tw_dollar_close"),
    "tw_dollar_ret":   nan_count(rows, "tw_dollar_ret"),
}

# Sanity: fomc_rate_decision and co_holiday returns untouched
fomc_nan_after  = nan_count(rows, "fomc_rate_decision")
colret_nan_after = nan_count(rows, "colcap_ret")
print(f"\n  Sanity checks (should be unchanged):")
print(f"    fomc_rate_decision NaN : {fomc_nan_after:,}  (expected ~1,702)")
print(f"    colcap_ret NaN         : {colret_nan_after:,}   (expected ~123)")

# ── Overwrite CSV ─────────────────────────────────────────────────────────────
print(f"\nOverwriting calendar_master.csv ...")
with open(MASTER, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print(f"  Done. {len(rows):,} rows written.")

# ── Before/after table ────────────────────────────────────────────────────────
n_rows = len(rows)
print(f"\n{'Column':<20} {'NaN before':>12} {'NaN after':>10}  {'Status'}")
print("-" * 60)
for col in ["fedfunds", "tw_dollar_close", "tw_dollar_ret"]:
    b = before[col]
    a = after[col]
    status = "FIXED" if a < b else ("OK" if a == 0 else "CHECK")
    print(f"{col:<20} {b:>12,} {a:>10,}  {status}")

# ── Append fix note to report ─────────────────────────────────────────────────
fix_note_lines = [
    "",
    "=" * 66,
    "  POST-FIX APPLIED (after initial Step 1.5 run)",
    "=" * 66,
    "",
    "FIX 1 -- fedfunds forward-fill",
    f"  fedfunds NaN : {before['fedfunds']:,} -> {after['fedfunds']}",
    "  Method: carry last observed monthly value forward to each",
    "  trading day. Standard treatment for policy rate series.",
    "",
    "  Unique rate values (with date ranges):",
    f"  {'Rate':>8}  {'First date':>12}  {'Last date':>12}",
]
for rate in sorted(rate_first, key=lambda r: rate_first[r]):
    fix_note_lines.append(
        f"  {rate:>8.4f}  {rate_first[rate]:>12}  {rate_last[rate]:>12}"
    )
fix_note_lines += [
    "",
    "FIX 2 -- tw_dollar_close gap repair + tw_dollar_ret recompute",
    f"  tw_dollar_close NaN : {before['tw_dollar_close']:,} -> {after['tw_dollar_close']}",
    f"  tw_dollar_ret NaN   : {before['tw_dollar_ret']:,} -> {after['tw_dollar_ret']}",
    "  Method: forward-fill close prices, recompute pct-change returns.",
    "  tw_dollar is a US series; gaps are data absences not market closures.",
    "",
    "COLUMNS NOT TOUCHED (by design):",
    "  fomc_rate_decision  -- empty on non-statement days is correct",
    "  colcap_ret / usdcop_ret -- empty on co_holiday_fill days is correct",
    "",
    "BEFORE/AFTER SUMMARY:",
    f"  {'Column':<22} {'NaN before':>10} {'NaN after':>10}",
]
for col in ["fedfunds", "tw_dollar_close", "tw_dollar_ret"]:
    fix_note_lines.append(
        f"  {col:<22} {before[col]:>10,} {after[col]:>10}"
    )
fix_note_lines.append("")

with open(OUT_RPT, "a", encoding="utf-8") as fh:
    fh.write("\n".join(fix_note_lines) + "\n")

print(f"\nReport updated -> {OUT_RPT}")
print("Done.")
