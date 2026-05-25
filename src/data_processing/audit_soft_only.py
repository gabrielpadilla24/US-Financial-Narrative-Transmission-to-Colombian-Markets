"""
Audit script: re-tags corpus_filtered.csv as 'strong' or 'soft_only',
prints 30 random soft_only headlines + top-20 headline words.
"""

import csv
import re
import random
from collections import Counter

csv.field_size_limit(10_000_000)

INPUT   = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/corpus_filtered.csv"
OUT_CSV = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/corpus_filtered_tagged.csv"
OUT_TXT = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/soft_only_sample.txt"

BUSINESS_SECTIONS = {"business", "money"}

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

UK_NOISE_PATTERNS = [
    r"\buk\b", r"\bbrexit\b", r"\bbritish\b", r"\bbritain\b",
    r"\bsterling\b", r"\bftse\b",
]

strong_re   = re.compile("|".join(STRONG_PATTERNS),   re.IGNORECASE)
soft_re     = re.compile("|".join(SOFT_PATTERNS),     re.IGNORECASE)
uk_noise_re = re.compile("|".join(UK_NOISE_PATTERNS), re.IGNORECASE)

STOPWORDS = {
    "the","a","an","in","of","to","for","and","is","are","its","on","at",
    "by","with","as","it","be","was","has","that","this","from","will",
    "how","why","what","but","or","not","have","been","more","than","up",
    "down","after","over","new","says","said","could","would","about",
    "into","s","us",
}

# ── Re-tag ────────────────────────────────────────────────────────────────────
rows = []
soft_only_rows = []

with open(INPUT, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    fieldnames = reader.fieldnames + ["filter_reason"]

    for row in reader:
        sec = (row.get("sectionId") or "").strip().lower()
        headline = row.get("headline", "") or row.get("webTitle", "") or ""
        trail    = row.get("trailText", "") or ""
        body     = (row.get("bodyText", "") or "")[:2000]
        txt      = f"{headline} {trail} {body}"

        has_strong = bool(strong_re.search(txt))
        has_soft   = bool(soft_re.search(txt))
        uk_signal  = f"{headline} {row.get('trailText', '') or ''}"
        is_uk_noise = bool(uk_noise_re.search(uk_signal))

        if has_strong:
            reason = "strong"
        elif sec in BUSINESS_SECTIONS and has_soft and not is_uk_noise:
            reason = "soft_only"
        else:
            reason = "strong"   # fallback (shouldn't happen in filtered corpus)

        row["filter_reason"] = reason
        rows.append(row)
        if reason == "soft_only":
            soft_only_rows.append(row)

# ── Write tagged CSV ──────────────────────────────────────────────────────────
with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# ── 30 random soft_only headlines ─────────────────────────────────────────────
random.seed(42)
sample = random.sample(soft_only_rows, min(30, len(soft_only_rows)))
sample_headlines = [
    (r.get("headline") or r.get("webTitle") or "").strip()
    for r in sample
]

# ── Top-20 words in soft_only headlines ───────────────────────────────────────
word_counter = Counter()
for r in soft_only_rows:
    h = (r.get("headline") or r.get("webTitle") or "").lower()
    words = re.findall(r"[a-z]+", h)
    word_counter.update(w for w in words if w not in STOPWORDS and len(w) > 1)

top20 = word_counter.most_common(20)

# ── Build output text ─────────────────────────────────────────────────────────
lines = [
    "=" * 65,
    "  SOFT-ONLY AUDIT REPORT",
    "=" * 65,
    f"  Total soft_only articles : {len(soft_only_rows):,}",
    f"  Total strong articles    : {sum(1 for r in rows if r['filter_reason']=='strong'):,}",
    f"  Total in corpus          : {len(rows):,}",
    "",
    "─" * 65,
    "  30 RANDOM SOFT_ONLY HEADLINES (seed=42)",
    "─" * 65,
]
for i, h in enumerate(sample_headlines, 1):
    lines.append(f"  {i:>2}. {h}")

lines += [
    "",
    "─" * 65,
    "  TOP 20 WORDS IN SOFT_ONLY HEADLINES",
    "─" * 65,
    f"  {'Rank':<6} {'Word':<25} {'Count':>6}",
]
for rank, (word, count) in enumerate(top20, 1):
    lines.append(f"  {rank:<6} {word:<25} {count:>6}")

lines += ["", "=" * 65]

output_text = "\n".join(lines)

with open(OUT_TXT, "w", encoding="utf-8") as fh:
    fh.write(output_text + "\n")

print(output_text)
print(f"\nTagged CSV → {OUT_CSV}")
print(f"Sample TXT → {OUT_TXT}")
