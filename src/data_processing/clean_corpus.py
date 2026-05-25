"""
Step 1.2 — Deduplication and bodyText Cleaning
Input:  corpus_filtered.csv  (17,808 articles)
Output: corpus_clean.csv     (final cleaned corpus for FinBERT)
        step_1_2_cleaning_report.txt
"""

import csv
import re
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher

csv.field_size_limit(10_000_000)

INPUT    = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/corpus_filtered.csv"
OUT_CSV  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/corpus_clean.csv"
OUT_RPT  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/step_1_2_cleaning_report.txt"

# ── Boilerplate strings (case-insensitive) ──────────────────────────────────
BOILERPLATE = [
    "Sign up to the daily Business Today email",
    "Sign up to Business Today",
    "Subscribe to Guardian business",
    "Follow Guardian Business",
    "This article contains affiliate links",
    "Guardian Morning Briefing",
    "Sign up to First Edition",
    "Get the free Morning Briefing email",
    "Photograph:",
    "All photographs by",
]
# Build regex: match each phrase and everything to end of that sentence/line
# or just remove the phrase itself (phrase is usually a fragment, not a sentence)
boiler_re = re.compile(
    "|".join(re.escape(p) for p in BOILERPLATE),
    re.IGNORECASE
)
html_re   = re.compile(r"<[^>]+>")
url_re    = re.compile(r"https?://\S+")
ws_re     = re.compile(r"[ \t]+")
nl_re     = re.compile(r"\n{2,}")

def clean_body(text):
    if not text:
        return ""
    text = html_re.sub(" ", text)
    text = boiler_re.sub(" ", text)
    text = url_re.sub(" ", text)
    text = ws_re.sub(" ", text)           # collapse spaces/tabs
    text = text.replace("\n", " ")        # flatten newlines
    text = re.sub(r" {2,}", " ", text)    # collapse again after newline→space
    return text.strip()

def parse_date(s):
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S+00:00",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None

# ══════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════
print("Loading corpus_filtered.csv …")
rows = []
with open(INPUT, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    fieldnames = reader.fieldnames
    for row in reader:
        rows.append(row)

n_start = len(rows)
print(f"  Loaded {n_start:,} articles")

# ── Measure avg bodyText length before cleaning ─────────────────
avg_body_before = (
    sum(len(r.get("bodyText", "") or "") for r in rows) / n_start
)

# ══════════════════════════════════════════════════════════════════
# TASK 1 — DEDUPLICATION
# ══════════════════════════════════════════════════════════════════
print("\nTask 1: Deduplication …")

# 1a. Exact duplicate by id
seen_ids  = set()
dedup_id  = []
n_dup_id  = 0
for r in rows:
    rid = (r.get("id") or "").strip()
    if rid and rid in seen_ids:
        n_dup_id += 1
    else:
        if rid:
            seen_ids.add(rid)
        dedup_id.append(r)
print(f"  1a  Duplicate id     : {n_dup_id:>5,} removed  →  {len(dedup_id):,} remain")

# 1b. Exact duplicate by headline
seen_hl   = set()
dedup_hl  = []
n_dup_hl  = 0
for r in dedup_id:
    hl = (r.get("headline") or r.get("webTitle") or "").strip().lower()
    if hl and hl in seen_hl:
        n_dup_hl += 1
    else:
        if hl:
            seen_hl.add(hl)
        dedup_hl.append(r)
print(f"  1b  Duplicate headline: {n_dup_hl:>5,} removed  →  {len(dedup_hl):,} remain")

# 1c. Near-duplicate by headline similarity (within 7-day windows)
# Sort by date first so we always keep the earliest
def sort_key(r):
    d = parse_date(r.get("webPublicationDate", ""))
    return d if d else datetime.min.replace(tzinfo=timezone.utc)

dedup_hl.sort(key=sort_key)

# Build 7-day windows: group articles into overlapping buckets by week
# Efficient approach: sliding comparison only within same week bucket
from collections import deque as _deque

n_dup_near = 0
kept_near  = []
# Use a sliding window deque of (headline, date) for recent articles
window = _deque()   # (normalised_headline, pub_date)
WINDOW_DAYS = 7
THRESHOLD   = 0.85

for r in dedup_hl:
    pub_date = sort_key(r)
    hl_raw   = (r.get("headline") or r.get("webTitle") or "").strip()
    hl_norm  = hl_raw.lower()

    # Evict articles older than 7 days from the window
    while window and (pub_date - window[0][1]).days > WINDOW_DAYS:
        window.popleft()

    # Check similarity against everything in the window
    is_near_dup = False
    for (w_hl, _) in window:
        ratio = SequenceMatcher(None, hl_norm, w_hl, autojunk=False).ratio()
        if ratio >= THRESHOLD:
            is_near_dup = True
            break

    if is_near_dup:
        n_dup_near += 1
    else:
        window.append((hl_norm, pub_date))
        kept_near.append(r)

print(f"  1c  Near-dup headline : {n_dup_near:>5,} removed  →  {len(kept_near):,} remain")

total_dedup_removed = n_dup_id + n_dup_hl + n_dup_near
n_after_dedup = len(kept_near)
print(f"\n  Total duplicates removed: {total_dedup_removed:,}")
print(f"  Articles after deduplication: {n_after_dedup:,}")

# ══════════════════════════════════════════════════════════════════
# TASK 2 — BODYTEXT CLEANING
# ══════════════════════════════════════════════════════════════════
print("\nTask 2: bodyText cleaning …")

n_stub = 0
cleaned = []
for r in kept_near:
    raw_body = r.get("bodyText", "") or ""
    clean_b  = clean_body(raw_body)

    # 2e. Drop stubs
    if len(clean_b) < 100:
        n_stub += 1
        continue

    r = dict(r)
    r["bodyText"] = clean_b
    cleaned.append(r)

print(f"  Stubs removed (bodyText < 100 chars): {n_stub:,}")
print(f"  Articles after stub removal: {len(cleaned):,}")

# ══════════════════════════════════════════════════════════════════
# TASK 3 — FIELD CLEANING
# ══════════════════════════════════════════════════════════════════
print("\nTask 3: Field cleaning …")

for r in cleaned:
    # 3a. Strip whitespace from text fields
    for f in ("headline", "trailText", "byline"):
        if r.get(f):
            r[f] = r[f].strip()

    # 3b. wordcount → int
    wc = r.get("wordcount", "")
    try:
        r["wordcount"] = int(float(wc))
    except (ValueError, TypeError):
        r["wordcount"] = ""

    # 3c/3d. webPublicationDate → clean ISO string + date column YYYY-MM-DD
    dt = parse_date(r.get("webPublicationDate", ""))
    if dt:
        r["webPublicationDate"] = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        r["date"] = dt.strftime("%Y-%m-%d")
    else:
        r["date"] = ""

print(f"  Field cleaning done on {len(cleaned):,} articles")

# ══════════════════════════════════════════════════════════════════
# TASK 4 — QUALITY REPORT
# ══════════════════════════════════════════════════════════════════
print("\nTask 4: Computing quality stats …")

n_final = len(cleaned)
avg_body_after = sum(len(r.get("bodyText","") or "") for r in cleaned) / n_final
avg_wc = (
    sum(int(r["wordcount"]) for r in cleaned if str(r.get("wordcount","")).isdigit())
    / sum(1 for r in cleaned if str(r.get("wordcount","")).isdigit())
)

year_dist = defaultdict(int)
for r in cleaned:
    dt = parse_date(r.get("webPublicationDate",""))
    if dt:
        year_dist[dt.year] += 1

lines = [
    "=" * 62,
    "  STEP 1.2 — DEDUPLICATION & BODYTEXT CLEANING REPORT",
    "=" * 62,
    "",
    "── INPUT ──────────────────────────────────────────────",
    f"  Articles in corpus_filtered.csv   : {n_start:>7,}",
    "",
    "── TASK 1: DEDUPLICATION ──────────────────────────────",
    f"  1a  Exact duplicate id            : {n_dup_id:>7,} removed",
    f"  1b  Exact duplicate headline      : {n_dup_hl:>7,} removed",
    f"  1c  Near-duplicate headline (≥0.85): {n_dup_near:>6,} removed",
    f"      (7-day sliding window, SequenceMatcher)",
    f"  ─────────────────────────────────────────────────────",
    f"  Total duplicates removed          : {total_dedup_removed:>7,}",
    f"  Articles after deduplication      : {n_after_dedup:>7,}",
    "",
    "── TASK 2: BODYTEXT CLEANING ──────────────────────────",
    f"  Stubs removed (bodyText < 100 ch) : {n_stub:>7,}",
    f"  Articles after stub removal       : {n_final:>7,}",
    "",
    "── FINAL CORPUS ───────────────────────────────────────",
    f"  FINAL clean corpus                : {n_final:>7,} articles",
    f"  Total removed from 17,808         : {n_start - n_final:>7,}",
    "",
    "── BODYTEXT QUALITY ───────────────────────────────────",
    f"  Avg bodyText length BEFORE clean  : {avg_body_before:>9,.0f} chars",
    f"  Avg bodyText length AFTER  clean  : {avg_body_after:>9,.0f} chars",
    f"  Avg reduction                     : {(avg_body_before - avg_body_after):>9,.0f} chars  "
    f"({(avg_body_before - avg_body_after)/avg_body_before*100:.1f}%)",
    f"  Avg wordcount (final corpus)      : {avg_wc:>9,.0f} words",
    "",
    "── YEAR DISTRIBUTION (final corpus) ───────────────────",
]
for yr in sorted(year_dist):
    lines.append(f"  {yr}: {year_dist[yr]:,}")

lines += ["", "=" * 62]

report_text = "\n".join(lines)
print("\n" + report_text)

with open(OUT_RPT, "w", encoding="utf-8") as fh:
    fh.write(report_text + "\n")

# ══════════════════════════════════════════════════════════════════
# TASK 5 — WRITE OUTPUTS
# ══════════════════════════════════════════════════════════════════
print(f"\nTask 5: Writing corpus_clean.csv …")

# Ensure 'date' column is included in fieldnames
out_fields = list(fieldnames)
if "date" not in out_fields:
    out_fields = ["date"] + out_fields

with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(cleaned)

print(f"\n  corpus_clean.csv        → {OUT_CSV}")
print(f"  step_1_2_cleaning_report.txt → {OUT_RPT}")
print(f"\nDone. Final corpus: {n_final:,} articles.")
