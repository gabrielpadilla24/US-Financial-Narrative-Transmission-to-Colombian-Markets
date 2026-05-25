"""
Step 1.4 -- FOMC Statements & Minutes Processing
Thesis: US Financial Narrative Transmission to Colombian Markets
Author: Gabriel Padilla
"""

import csv
import re
from collections import Counter, defaultdict
from datetime import datetime

csv.field_size_limit(10_000_000)

INPUT    = "/Users/gabrielpadilla/Desktop/Tesis/FOMC Dataset/communications.csv"
OUT_DOCS = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/fomc_clean.csv"
OUT_PARA = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/fomc_paragraphs.csv"
OUT_RPT  = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/step_1_4_fomc_report.txt"

DATE_START = datetime(2019, 1, 1)
DATE_END   = datetime(2026, 12, 31)

# ── Encoding cleanup ──────────────────────────────────────────────────────────
# The CSV contains mojibake from UTF-8 text mis-decoded as latin-1.
# U+00E2 (a-hat) is the first byte of many multi-byte sequences.
# We fix specific known sequences, then catch remaining strays.
ENCODING_SUBS = [
    # en-dash / em-dash / hyphens
    ("\u00e2\u0080\u0094", "--"),
    ("\u00e2\u0080\u0093", "-"),
    ("\u00e2\u0080\u0091", "-"),
    ("\u00e2\u0080\u0095", "-"),
    ("\u00e2\u0080\u0096", "-"),
    # smart quotes
    ("\u00e2\u0080\u009c", '"'),
    ("\u00e2\u0080\u009d", '"'),
    ("\u00e2\u0080\u0098", "'"),
    ("\u00e2\u0080\u0099", "'"),
    # ellipsis
    ("\u00e2\u0080\u00a6", "..."),
]

FRAC_RE = re.compile(r"(\d)\u00e2(1/[234]|3/4)")

def fix_encoding(text):
    for bad, good in ENCODING_SUBS:
        text = text.replace(bad, good)
    # fraction artifacts: 3-hat-1/2 -> 3-1/2
    text = FRAC_RE.sub(lambda m: m.group(1) + "-" + m.group(2), text)
    # catch remaining lone a-hat
    text = text.replace("\u00e2", "-")
    return text

# ── Text cleaning ─────────────────────────────────────────────────────────────
HTML_RE = re.compile(r"<[^>]+>")
URL_RE  = re.compile(r"https?://\S+")
WS_RE   = re.compile(r"[ \t]{2,}")

BOILERPLATE_FOMC = [
    re.compile(r"For\s+release\s+at\s+\d.*?(?:a\.m\.|p\.m\.).*", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$", re.MULTILINE),
    re.compile(r"Federal Open Market Committee\s*$", re.MULTILINE),
    re.compile(r"Minutes of the Federal Open Market Committee[^\n]*\n", re.IGNORECASE),
    re.compile(r"Board of Governors of the Federal Reserve System", re.IGNORECASE),
    re.compile(r"^\s*_+\s*$", re.MULTILINE),
    re.compile(r"\[SECTION\]", re.IGNORECASE),
    re.compile(r"Voting for\s+(?:the\s+)?(?:this\s+)?(?:monetary\s+policy\s+)?"
               r"action:.*?(?=\n\n|\Z)", re.DOTALL | re.IGNORECASE),
    re.compile(r"Voting against\s+(?:this\s+)?(?:action:)?.*?(?=\n\n|\Z)",
               re.DOTALL | re.IGNORECASE),
    re.compile(r"This\s+action\s+was\s+taken\s+under\s+the\s+authority\s+and\s+by"
               r".*?(?=\n\n|\Z)", re.DOTALL | re.IGNORECASE),
]

def clean_text(text):
    if not text:
        return ""
    text = fix_encoding(text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub("", text)
    for bp in BOILERPLATE_FOMC:
        text = bp.sub(" ", text)
    text = WS_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# ── Date parsing ──────────────────────────────────────────────────────────────
def parse_date(s):
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None

# ── Rate decision extraction ──────────────────────────────────────────────────
HIKE_RE     = re.compile(r"(?:decided\s+to\s+)?(?:raise[sd]?|increase[sd]?|hike[sd]?)\s+"
                         r"the\s+target\s+range", re.IGNORECASE)
CUT_RE      = re.compile(r"(?:decided\s+to\s+)?(?:lower(?:ed)?|decrease[sd]?|"
                         r"reduc(?:e[sd]?|ing)|cut)\s+the\s+target\s+range", re.IGNORECASE)
HOLD_RE     = re.compile(r"(?:decided\s+to\s+)?(?:maintain|keep|kept)\s+the\s+target\s+range",
                         re.IGNORECASE)
HIKE_LEGACY = re.compile(r"increase[sd]?\s+(?:its\s+)?target\s+for\s+the\s+federal\s+funds\s+rate",
                         re.IGNORECASE)
CUT_LEGACY  = re.compile(r"(?:lower(?:ed)?|decrease[sd]?|reduc(?:e[sd]?|ing))\s+(?:its\s+)?"
                         r"target\s+for\s+the\s+federal\s+funds\s+rate", re.IGNORECASE)
HOLD_LEGACY = re.compile(r"(?:maintain|keep|kept)\s+(?:its\s+)?target\s+for\s+the\s+"
                         r"federal\s+funds\s+rate", re.IGNORECASE)

def extract_rate_decision(text):
    for pat, label in [(HIKE_RE, "hike"), (HIKE_LEGACY, "hike"),
                       (CUT_RE,  "cut"),  (CUT_LEGACY,  "cut"),
                       (HOLD_RE, "hold"), (HOLD_LEGACY, "hold")]:
        if pat.search(text):
            return label
    return "unknown"

# ── Statement paragraph classifier ───────────────────────────────────────────
ECON_SIG = re.compile(
    r"economic\s+activity|labor\s+market|job\s+gain|unemployment|inflation|"
    r"price\s+stability|gdp|output|consumer\s+spending|business\s+fixed|"
    r"housing|financial\s+conditions|banking\s+sector|credit\s+condition|"
    r"global\s+economic", re.IGNORECASE)
POLICY_SIG = re.compile(
    r"decided\s+to|committee\s+(?:voted|decided|agreed)|target\s+range|"
    r"federal\s+funds\s+rate|basis\s+point|asset\s+purchase|"
    r"quantitative\s+eas|balance\s+sheet|open\s+market\s+operation", re.IGNORECASE)
GUIDANCE_SIG = re.compile(
    r"going\s+forward|in\s+(?:future|subsequent)\s+meeting|over\s+time|"
    r"in\s+coming\s+(?:months|quarters|meetings)|"
    r"will\s+(?:continue|monitor|assess|remain|be\s+prepared)|"
    r"appropriate\s+(?:stance|level|path)|extent\s+and\s+timing|"
    r"incoming\s+(?:data|information)|longer.?run|dual\s+mandate|"
    r"symmetric\s+(?:2|two)\s+percent|would\s+be\s+prepared|attainment\s+of",
    re.IGNORECASE)

def classify_stmt_para(para):
    scores = {
        "economic_assessment": len(ECON_SIG.findall(para)),
        "policy_decision":     len(POLICY_SIG.findall(para)),
        "forward_guidance":    len(GUIDANCE_SIG.findall(para)),
    }
    best = max(scores.values())
    if best == 0:
        return "economic_assessment"
    return max(scores, key=lambda k: scores[k])

# ── Minutes section classifier ────────────────────────────────────────────────
MINUTES_SECS = {
    "financial_markets":    re.compile(r"Developments?\s+in\s+Financial\s+Markets|"
                                       r"Financial\s+Markets?\s+and\s+Open\s+Market",
                                       re.IGNORECASE),
    "staff_review_economy": re.compile(r"Staff\s+Review\s+of\s+(?:the\s+)?Economic|"
                                       r"Staff\s+Economic\s+Outlook", re.IGNORECASE),
    "staff_review_finance": re.compile(r"Staff\s+Review\s+of\s+(?:the\s+)?Financial",
                                       re.IGNORECASE),
    "participants_views":   re.compile(r"Participants['\u2019]?\s+Views|"
                                       r"Participants['\u2019]\s+Discussion|"
                                       r"Committee\s+Participants['\u2019]?\s+Views",
                                       re.IGNORECASE),
    "committee_policy":     re.compile(r"Committee\s+Policy\s+(?:Action|Decision)",
                                       re.IGNORECASE),
    "staff_projections":    re.compile(r"Staff\s+(?:Economic\s+)?Projections?",
                                       re.IGNORECASE),
}

def classify_minutes_para(para):
    for label, pat in MINUTES_SECS.items():
        if pat.search(para):
            return label
    return "other"

# ── Paragraph splitter ────────────────────────────────────────────────────────
def split_paragraphs(text, min_chars=80):
    raw = re.split(r"\n{2,}", text)
    out = []
    for p in raw:
        p = re.sub(r"\s+", " ", p.strip())
        if len(p) >= min_chars:
            out.append(p)
    return out

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
print("Loading communications.csv ...")
raw_rows = []
with open(INPUT, newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        raw_rows.append(row)
print(f"  Loaded {len(raw_rows):,} total documents")

type_counts_all = Counter(r["Type"] for r in raw_rows)

rows_in_range, rows_outside = [], []
for r in raw_rows:
    d = parse_date(r.get("Date", ""))
    if d and DATE_START <= d <= DATE_END:
        rows_in_range.append(r)
    else:
        rows_outside.append(r)

type_counts_range = Counter(r["Type"] for r in rows_in_range)
print(f"  In scope (2019-2026): {len(rows_in_range):,}  "
      f"(Statements: {type_counts_range['Statement']}, "
      f"Minutes: {type_counts_range['Minute']})")

doc_rows, para_rows = [], []
para_id = 0
rate_decisions = Counter()
unknown_stmts  = []
section_para_counts = defaultdict(int)

for r in rows_in_range:
    doc_type     = r["Type"].strip()
    event_date   = parse_date(r["Date"])
    release_date = parse_date(r.get("Release Date", "")) or event_date
    raw_text     = r.get("Text", "") or ""

    text_clean   = clean_text(raw_text)
    n_words      = len(text_clean.split())
    n_chars      = len(text_clean)

    rate_decision = ""
    if doc_type == "Statement":
        rate_decision = extract_rate_decision(text_clean)
        rate_decisions[rate_decision] += 1
        if rate_decision == "unknown":
            unknown_stmts.append((event_date.strftime("%Y-%m-%d"), text_clean[:200]))

    lag_days = (release_date - event_date).days

    paragraphs   = split_paragraphs(text_clean)
    n_paragraphs = len(paragraphs)

    doc_rows.append({
        "doc_id":        f"{doc_type[:4].lower()}_{event_date.strftime('%Y%m%d')}",
        "doc_type":      doc_type,
        "event_date":    event_date.strftime("%Y-%m-%d"),
        "release_date":  release_date.strftime("%Y-%m-%d"),
        "lag_days":      lag_days,
        "rate_decision": rate_decision,
        "n_paragraphs":  n_paragraphs,
        "n_words":       n_words,
        "n_chars":       n_chars,
        "text_clean":    text_clean,
    })

    for p_idx, para in enumerate(paragraphs):
        para_id += 1
        section = (classify_stmt_para(para) if doc_type == "Statement"
                   else classify_minutes_para(para))
        section_para_counts[f"{doc_type}::{section}"] += 1
        para_rows.append({
            "para_id":       para_id,
            "doc_id":        f"{doc_type[:4].lower()}_{event_date.strftime('%Y%m%d')}",
            "doc_type":      doc_type,
            "event_date":    event_date.strftime("%Y-%m-%d"),
            "release_date":  release_date.strftime("%Y-%m-%d"),
            "rate_decision": rate_decision,
            "para_index":    p_idx,
            "section":       section,
            "n_words":       len(para.split()),
            "text":          para,
        })

# ── Write outputs ─────────────────────────────────────────────────────────────
DOC_FIELDS  = ["doc_id","doc_type","event_date","release_date","lag_days",
               "rate_decision","n_paragraphs","n_words","n_chars","text_clean"]
PARA_FIELDS = ["para_id","doc_id","doc_type","event_date","release_date",
               "rate_decision","para_index","section","n_words","text"]

with open(OUT_DOCS, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=DOC_FIELDS)
    w.writeheader(); w.writerows(doc_rows)

with open(OUT_PARA, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=PARA_FIELDS)
    w.writeheader(); w.writerows(para_rows)

# ── Report ────────────────────────────────────────────────────────────────────
stmts = [d for d in doc_rows if d["doc_type"] == "Statement"]
mins  = [d for d in doc_rows if d["doc_type"] == "Minute"]

avg_lag       = sum(d["lag_days"] for d in mins) / len(mins) if mins else 0
avg_stmt_wds  = sum(d["n_words"] for d in stmts) / len(stmts) if stmts else 0
avg_min_wds   = sum(d["n_words"] for d in mins)  / len(mins)  if mins  else 0

year_dist = defaultdict(lambda: {"Statement": 0, "Minute": 0})
for d in doc_rows:
    year_dist[d["event_date"][:4]][d["doc_type"]] += 1

stmt_pc = {k.split("::")[1]: v for k, v in section_para_counts.items()
           if k.startswith("Statement")}
min_pc  = {k.split("::")[1]: v for k, v in section_para_counts.items()
           if k.startswith("Minute")}

all_dates = sorted(r["Date"] for r in raw_rows if r["Date"])

lines = [
    "=" * 64,
    "  STEP 1.4 -- FOMC COMMUNICATIONS PROCESSING REPORT",
    "=" * 64,
    "",
    "-- RAW DATASET -----------------------------------------------",
    f"  Total documents in CSV          : {len(raw_rows):>6,}",
    f"    Statements                    : {type_counts_all['Statement']:>6,}",
    f"    Minutes                       : {type_counts_all['Minute']:>6,}",
    f"  Date range (full dataset)       : {all_dates[0]} -> {all_dates[-1]}",
    "",
    "-- PROCESSED (2019-2026) -------------------------------------",
    f"  Documents in scope              : {len(rows_in_range):>6,}",
    f"    Statements                    : {type_counts_range['Statement']:>6,}",
    f"    Minutes                       : {type_counts_range['Minute']:>6,}",
    f"  Documents excluded (pre-2019)   : {len(rows_outside):>6,}",
    "",
    "-- DATE DISTINCTION (event vs release) ----------------------",
    f"  Statements : event_date == release_date (same-day)",
    f"  Minutes    : avg lag event -> release : {avg_lag:.1f} days (~3 weeks)",
    f"  Note: Colombian markets react to FOMC release dates,",
    f"  not meeting dates. This distinction is preserved in both",
    f"  output files via event_date and release_date columns.",
    "",
    "-- RATE DECISIONS (Statements only) -------------------------",
    f"  {'Decision':<12} {'Count':>6}  {'%':>6}",
]
total_stmts = len(stmts)
for dec in ["hold", "cut", "hike", "unknown"]:
    n   = rate_decisions.get(dec, 0)
    pct = n / total_stmts * 100 if total_stmts else 0
    lines.append(f"  {dec:<12} {n:>6,}  {pct:>5.1f}%")

if unknown_stmts:
    lines.append(f"\n  Statements with unknown rate decision ({len(unknown_stmts)}):")
    for ds, preview in unknown_stmts[:5]:
        lines.append(f"    [{ds}] {preview[:100]} ...")

lines += [
    "",
    "-- PARAGRAPH STATISTICS --------------------------------------",
    f"  Total paragraphs extracted      : {len(para_rows):>6,}",
    f"    From Statements               : {sum(d['n_paragraphs'] for d in stmts):>6,}",
    f"    From Minutes                  : {sum(d['n_paragraphs'] for d in mins):>6,}",
    f"  Avg paragraphs / Statement      : "
    f"{sum(d['n_paragraphs'] for d in stmts)/len(stmts):.1f}",
    f"  Avg paragraphs / Minute         : "
    f"{sum(d['n_paragraphs'] for d in mins)/len(mins):.1f}",
    "",
    "  Statement paragraph section breakdown:",
]
for sec in ["economic_assessment", "policy_decision", "forward_guidance"]:
    lines.append(f"    {sec:<25} {stmt_pc.get(sec, 0):>5,}")

lines += ["", "  Minutes paragraph section breakdown:"]
for sec in sorted(min_pc, key=lambda k: -min_pc[k]):
    lines.append(f"    {sec:<28} {min_pc[sec]:>5,}")

lines += [
    "",
    "-- DOCUMENT QUALITY ------------------------------------------",
    f"  Avg words / Statement           : {avg_stmt_wds:>7,.0f}",
    f"  Avg words / Minute              : {avg_min_wds:>7,.0f}",
    "",
    "-- ANNUAL DISTRIBUTION ---------------------------------------",
    f"  {'Year':<6} {'Statements':>12} {'Minutes':>10}",
]
for yr in sorted(year_dist):
    s = year_dist[yr]["Statement"]
    m = year_dist[yr]["Minute"]
    lines.append(f"  {yr:<6} {s:>12,} {m:>10,}")

lines += [
    "",
    "-- OUTPUT FILES ----------------------------------------------",
    f"  fomc_clean.csv       : {len(doc_rows):,} rows  (one per document)",
    f"  fomc_paragraphs.csv  : {len(para_rows):,} rows  (one per paragraph)",
    f"  step_1_4_fomc_report.txt : this file",
    "",
    "-- NEXT STEP -------------------------------------------------",
    "  Step 2.1: FinBERT sentiment scoring",
    "    Input A: corpus_clean.csv      (Guardian -- 17,716 articles)",
    "    Input B: fomc_paragraphs.csv   (FOMC -- paragraph-level)",
    "    Alignment key: release_date -> Colombian market trading dates",
    "",
    "=" * 64,
]

report_text = "\n".join(lines)
print("\n" + report_text)

with open(OUT_RPT, "w", encoding="utf-8") as fh:
    fh.write(report_text + "\n")

print(f"\nfomc_clean.csv       -> {OUT_DOCS}")
print(f"fomc_paragraphs.csv  -> {OUT_PARA}")
print(f"Report               -> {OUT_RPT}")
