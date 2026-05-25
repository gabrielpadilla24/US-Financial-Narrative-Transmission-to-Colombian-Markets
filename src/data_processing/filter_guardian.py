"""
Guardian News Filtering Script
Filters ~76k Guardian articles to US-macro relevant corpus for NLP sentiment analysis.
"""

import csv
import re
csv.field_size_limit(10_000_000)
from collections import defaultdict
from datetime import datetime

# ── Paths ────────────────────────────────────────────────────────────────────
INPUT  = "/Users/gabrielpadilla/Desktop/Tesis/Guardian/z_FINAL/guardian_2019_2025_MERGED.csv"
OUT_CSV = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/corpus_filtered.csv"
OUT_RPT = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/filtering_report.txt"

# ── Section lists ─────────────────────────────────────────────────────────────
KEEP_SECTIONS = {
    "business", "money", "us-news", "technology",
    "environment", "world", "politics",
}
DROP_SECTIONS = {
    "sport", "football", "cricket", "tennis", "rugby", "film",
    "music", "television", "culture", "stage", "books", "food",
    "travel", "fashion", "lifestyle", "artanddesign", "society",
    "education", "healthcare", "uk-news", "australia-news",
}
BUSINESS_SECTIONS = {"business", "money"}

# ── Keywords ──────────────────────────────────────────────────────────────────
STRONG_PATTERNS = [
    r"federal reserve", r"\bthe fed\b", r"\bfomc\b", r"fed funds",
    r"interest rate", r"rate hike", r"rate cut",
    r"quantitative easing", r"jay powell", r"jerome powell",
    r"s&p\s*500", r"\bsp500\b", r"dow jones", r"\bnasdaq\b",
    r"wall street", r"stock market", r"treasury yield", r"yield curve",
    r"\binflation\b", r"\bcpi\b", r"\bpce\b", r"unemployment rate",
    r"non.?farm payroll", r"jobs report",
    r"\brecession\b", r"\bstagflation\b", r"soft landing",
    r"silicon valley bank", r"\bsvb\b", r"bank run", r"banking crisis",
    r"\bfdic\b", r"debt ceiling",
    r"trade war", r"\btariff\b", r"covid.{0,30}econom", r"pandemic.{0,30}market",
    r"ukraine.{0,60}(oil|gas|sanction|market)", r"\bopec\b",
    r"oil price", r"crude oil",
    r"us gdp", r"us economy", r"american economy",
    r"tax cut", r"\bstimulus\b", r"janet yellen",
]

SOFT_PATTERNS = [
    r"\bmarket\b", r"\binvestor\b", r"\bshares\b", r"\bstocks\b",
    r"\bdollar\b", r"\bcurrency\b", r"economic growth",
    r"\beconomy\b", r"\bgdp\b",
]

# UK-noise filter: applied only to soft_only candidates (business/money,
# soft match but no strong match). If headline+trailText matches any of
# these UK-domestic signals, the article is dropped.
UK_NOISE_PATTERNS = [
    r"\buk\b", r"\bbrexit\b", r"\bbritish\b", r"\bbritain\b",
    r"\bsterling\b", r"\bftse\b",
]

strong_re   = re.compile("|".join(STRONG_PATTERNS),   re.IGNORECASE)
soft_re     = re.compile("|".join(SOFT_PATTERNS),     re.IGNORECASE)
uk_noise_re = re.compile("|".join(UK_NOISE_PATTERNS), re.IGNORECASE)

DATE_START = datetime(2019, 1, 1)
DATE_END   = datetime(2025, 12, 31, 23, 59, 59)

# ── Stats counters ────────────────────────────────────────────────────────────
total_input      = 0
dropped_date     = 0
dropped_section  = 0
dropped_keyword  = 0
dropped_uk_noise = 0
kept_strong      = 0
kept_soft        = 0   # business/money only, passed UK-noise filter

section_stats = defaultdict(lambda: {"total": 0, "kept": 0})
year_stats    = defaultdict(int)

kept_rows = []

# ── Main loop ─────────────────────────────────────────────────────────────────
with open(INPUT, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    fieldnames = reader.fieldnames

    for row in reader:
        total_input += 1

        # 1. Date filter
        raw_date = row.get("webPublicationDate", "")
        try:
            pub_date = datetime.fromisoformat(raw_date.replace("Z", "+00:00").replace("+00:00", ""))
        except Exception:
            dropped_date += 1
            continue
        if not (DATE_START <= pub_date <= DATE_END):
            dropped_date += 1
            continue

        # 2. Section filter
        sec = (row.get("sectionId") or "").strip().lower()
        section_stats[sec]["total"] += 1

        if sec in DROP_SECTIONS:
            dropped_section += 1
            continue
        if sec not in KEEP_SECTIONS:
            dropped_section += 1
            continue

        # 3. Build search text (headline + trailText + first 2000 chars bodyText)
        headline   = row.get("headline", "") or row.get("webTitle", "") or ""
        trail      = row.get("trailText", "") or ""
        body       = (row.get("bodyText", "") or "")[:2000]
        search_txt = f"{headline} {trail} {body}"

        has_strong = bool(strong_re.search(search_txt))
        has_soft   = bool(soft_re.search(search_txt))

        # UK-noise check uses only headline + trailText (not body)
        uk_signal_txt = f"{headline} {trail}"
        is_uk_noise   = bool(uk_noise_re.search(uk_signal_txt))

        keep = False
        if sec in BUSINESS_SECTIONS:
            if has_strong:
                keep = True
                kept_strong += 1
            elif has_soft and not is_uk_noise:
                keep = True
                kept_soft += 1
            elif has_soft and is_uk_noise:
                dropped_uk_noise += 1
        else:
            keep = has_strong
            if keep:
                kept_strong += 1

        if not keep:
            if not (sec in BUSINESS_SECTIONS and has_soft and is_uk_noise):
                dropped_keyword += 1
            continue

        section_stats[sec]["kept"] += 1
        year_stats[pub_date.year] += 1
        kept_rows.append(row)

# ── Sort by date ──────────────────────────────────────────────────────────────
def parse_date(r):
    try:
        return datetime.fromisoformat(r["webPublicationDate"].replace("Z", ""))
    except Exception:
        return datetime.min

kept_rows.sort(key=parse_date)

# ── Write corpus CSV ──────────────────────────────────────────────────────────
with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(kept_rows)

# ── Write report ──────────────────────────────────────────────────────────────
total_kept = len(kept_rows)
pct = (total_kept / total_input * 100) if total_input else 0

lines = [
    "=" * 60,
    "  GUARDIAN CORPUS FILTERING REPORT",
    "=" * 60,
    f"  Input articles  : {total_input:>8,}",
    f"  Kept articles   : {total_kept:>8,}  ({pct:.1f}% retained)",
    f"  Dropped (date)  : {dropped_date:>8,}",
    f"  Dropped (section): {dropped_section:>7,}",
    f"  Dropped (keyword): {dropped_keyword:>7,}",
    f"  Dropped (UK noise): {dropped_uk_noise:>6,}  (soft-only + UK domestic signal)",
    "",
    "FILTER REASON BREAKDOWN (kept)",
    "-" * 40,
    f"  Strong keyword match : {kept_strong:>6,}",
    f"  Soft keyword only    : {kept_soft:>6,}  (business/money only)",
    "",
    "SECTION BREAKDOWN",
    "-" * 40,
    f"  {'Section':<22} {'Total':>7} {'Kept':>7} {'%':>6}",
]
for sec in sorted(section_stats):
    t = section_stats[sec]["total"]
    k = section_stats[sec]["kept"]
    p = (k / t * 100) if t else 0
    lines.append(f"  {sec:<22} {t:>7,} {k:>7,} {p:>5.1f}%")

lines += [
    "",
    "ARTICLES PER YEAR (final corpus)",
    "-" * 40,
]
for yr in sorted(year_stats):
    lines.append(f"  {yr}: {year_stats[yr]:,}")

lines += ["", "=" * 60]

report_text = "\n".join(lines)
with open(OUT_RPT, "w", encoding="utf-8") as fh:
    fh.write(report_text + "\n")

# ── Console summary ───────────────────────────────────────────────────────────
print(f"\nInput : {total_input:,} articles")
print(f"Output: {total_kept:,} articles")
print(f"Kept  : {pct:.1f}%")
print(f"\nFull report → {OUT_RPT}")
print(f"Corpus CSV  → {OUT_CSV}")
