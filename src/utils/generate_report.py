"""
Generates step_1_1_methodology_report.pdf
Thesis: US Financial Narrative Transmission to Colombian Markets
Author: Gabriel Padilla
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.platypus.flowables import Flowable
from datetime import date

OUT = "/Users/gabrielpadilla/Desktop/Tesis/Data Clean & Preprocessing/step_1_1_methodology_report.pdf"

# ── Colour palette ─────────────────────────────────────────────────────────
DARK      = colors.HexColor("#1a1a2e")
ACCENT    = colors.HexColor("#16213e")
BLUE      = colors.HexColor("#0f3460")
MIDBLUE   = colors.HexColor("#2563a8")
LIGHTBLUE = colors.HexColor("#dbeafe")
ROWALT    = colors.HexColor("#f0f4fb")
ROWHEAD   = colors.HexColor("#1e3a5f")
WHITE     = colors.white
LIGHTGREY = colors.HexColor("#f8f9fa")
BORDER    = colors.HexColor("#c5d3e8")
TEXT      = colors.HexColor("#1f2937")
MUTED     = colors.HexColor("#4b5563")
ORANGE    = colors.HexColor("#d97706")
GREEN     = colors.HexColor("#065f46")
GREENLT   = colors.HexColor("#d1fae5")
ORANGELT  = colors.HexColor("#fef3c7")

W, H = A4

# ── Styles ─────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def S(name, **kw):
    return ParagraphStyle(name, **kw)

TITLE_MAIN  = S("TitleMain",  fontName="Helvetica-Bold",   fontSize=20,
                textColor=WHITE, alignment=TA_CENTER, spaceAfter=6, leading=26)
TITLE_SUB   = S("TitleSub",   fontName="Helvetica",        fontSize=11,
                textColor=colors.HexColor("#93c5fd"), alignment=TA_CENTER, leading=16)
TITLE_META  = S("TitleMeta",  fontName="Helvetica",        fontSize=10,
                textColor=colors.HexColor("#bfdbfe"), alignment=TA_CENTER, leading=14)
SUMBOX_T    = S("SumBoxT",    fontName="Helvetica-Bold",   fontSize=12,
                textColor=DARK, alignment=TA_CENTER, spaceAfter=2)
SUMBOX_S    = S("SumBoxS",    fontName="Helvetica",        fontSize=10,
                textColor=MUTED, alignment=TA_CENTER)
SEC_HDR     = S("SecHdr",     fontName="Helvetica-Bold",   fontSize=13,
                textColor=BLUE, spaceBefore=14, spaceAfter=4, leading=18)
SUBSEC_HDR  = S("SubSecHdr",  fontName="Helvetica-Bold",   fontSize=10.5,
                textColor=MIDBLUE, spaceBefore=8, spaceAfter=3, leading=14)
BODY        = S("Body",       fontName="Helvetica",        fontSize=9.5,
                textColor=TEXT, leading=14, spaceAfter=5, alignment=TA_JUSTIFY)
BODY_SM     = S("BodySm",     fontName="Helvetica",        fontSize=9,
                textColor=TEXT, leading=13, spaceAfter=4, alignment=TA_JUSTIFY)
BULLET      = S("Bullet",     fontName="Helvetica",        fontSize=9.5,
                textColor=TEXT, leading=13, spaceAfter=2,
                leftIndent=14, firstLineIndent=-10)
CAPTION     = S("Caption",    fontName="Helvetica-Oblique",fontSize=8.5,
                textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8)
CODE        = S("Code",       fontName="Courier",          fontSize=8.5,
                textColor=colors.HexColor("#1e3a5f"), leading=12,
                leftIndent=10, backColor=LIGHTGREY, spaceAfter=2)
LABEL       = S("Label",      fontName="Helvetica-Bold",   fontSize=9,
                textColor=MUTED)
TH          = S("TH",         fontName="Helvetica-Bold",   fontSize=9,
                textColor=WHITE, alignment=TA_CENTER, leading=12)
TD          = S("TD",         fontName="Helvetica",        fontSize=9,
                textColor=TEXT, alignment=TA_CENTER, leading=12)
TDL         = S("TDL",        fontName="Helvetica",        fontSize=9,
                textColor=TEXT, alignment=TA_LEFT,   leading=12)
TDB         = S("TDB",        fontName="Helvetica-Bold",   fontSize=9,
                textColor=TEXT, alignment=TA_CENTER, leading=12)
NOTE        = S("Note",       fontName="Helvetica-Oblique",fontSize=8.5,
                textColor=MUTED, leading=12, spaceAfter=4)

# ── Helper: section rule ────────────────────────────────────────────────────
def sec_rule():
    return HRFlowable(width="100%", thickness=1, color=BORDER,
                      spaceAfter=2, spaceBefore=2)

def thin_rule():
    return HRFlowable(width="100%", thickness=0.5, color=BORDER,
                      spaceAfter=2, spaceBefore=2)

def sp(h=0.2):
    return Spacer(1, h * cm)

def bullet(text):
    return Paragraph(f"• {text}", BULLET)

# ── Table builder ───────────────────────────────────────────────────────────
def make_table(headers, rows, col_widths, note=None, alt=True, caption=None):
    """Returns a list of flowables (table + optional caption/note)."""
    head_row = [Paragraph(h, TH) for h in headers]
    body_rows = []
    for r in rows:
        body_rows.append([
            Paragraph(str(cell), TDL if i == 0 else TD)
            for i, cell in enumerate(r)
        ])
    data = [head_row] + body_rows
    style = [
        ("BACKGROUND",  (0, 0), (-1, 0),  ROWHEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [WHITE, ROWALT] if alt else [WHITE]),
        ("GRID",        (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0,0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",(0, 0), (-1, -1), 6),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
    ]
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle(style))
    out = [t]
    if caption:
        out.append(Paragraph(caption, CAPTION))
    if note:
        out.append(Paragraph(f"<i>Note: {note}</i>", NOTE))
    return out

# ── Custom cover flowable ───────────────────────────────────────────────────
class CoverBlock(Flowable):
    """Dark full-width header block for the cover page."""
    def __init__(self, width, height):
        Flowable.__init__(self)
        self.width  = width
        self.height = height

    def draw(self):
        c = self.canv
        c.setFillColor(DARK)
        c.rect(0, 0, self.width, self.height, fill=1, stroke=0)
        # accent stripe
        c.setFillColor(MIDBLUE)
        c.rect(0, 0, self.width, 3, fill=1, stroke=0)
        c.rect(0, self.height - 3, self.width, 3, fill=1, stroke=0)

class SummaryBox(Flowable):
    """Highlighted summary box."""
    def __init__(self, width, text_lines):
        Flowable.__init__(self)
        self.width = width
        self.text_lines = text_lines
        self.height = 1.7 * cm

    def draw(self):
        c = self.canv
        c.setFillColor(LIGHTBLUE)
        c.setStrokeColor(MIDBLUE)
        c.setLineWidth(1.2)
        c.roundRect(0, 0, self.width, self.height, 8, fill=1, stroke=1)
        y = self.height - 0.55 * cm
        for i, (txt, bold, size) in enumerate(self.text_lines):
            c.setFillColor(DARK)
            fn = "Helvetica-Bold" if bold else "Helvetica"
            c.setFont(fn, size)
            c.drawCentredString(self.width / 2, y, txt)
            y -= 0.55 * cm

class FunnelDiagram(Flowable):
    """Visual funnel showing article count reduction."""
    def __init__(self, width):
        Flowable.__init__(self)
        self.width = width
        self.height = 3.8 * cm

    def draw(self):
        c   = self.canv
        w   = self.width
        # boxes + arrows
        boxes = [
            (DARK,    "RAW CORPUS",           "76,124 articles",  "100%"),
            (MIDBLUE, "SECTION + KEYWORD",    "20,002 articles",  "26.3%"),
            (BLUE,    "UK NOISE REMOVAL",     "17,808 articles",  "23.4%"),
        ]
        bw   = w / 3.6
        gap  = (w - 3 * bw) / 2
        bh   = 1.0 * cm
        by   = 1.8 * cm

        for i, (col, label, n, pct) in enumerate(boxes):
            x = i * (bw + gap)
            c.setFillColor(col)
            c.roundRect(x, by, bw, bh, 4, fill=1, stroke=0)
            c.setFillColor(WHITE)
            c.setFont("Helvetica-Bold", 7)
            c.drawCentredString(x + bw/2, by + bh*0.62, label)
            c.setFont("Helvetica-Bold", 8.5)
            c.drawCentredString(x + bw/2, by + bh*0.28, n)
            # badge
            c.setFillColor(ORANGELT)
            c.roundRect(x + bw/2 - 1.1*cm, by + bh + 0.12*cm, 2.2*cm, 0.5*cm, 3, fill=1, stroke=0)
            c.setFillColor(ORANGE)
            c.setFont("Helvetica-Bold", 7.5)
            c.drawCentredString(x + bw/2, by + bh + 0.29*cm, pct)
            # arrow
            if i < 2:
                ax = x + bw + 2
                ay = by + bh/2
                c.setStrokeColor(MUTED)
                c.setFillColor(MUTED)
                c.setLineWidth(1)
                c.line(ax, ay, ax + gap - 4, ay)
                # arrowhead
                c.setLineWidth(0)
                p = c.beginPath()
                p.moveTo(ax + gap - 4, ay)
                p.lineTo(ax + gap - 10, ay + 3)
                p.lineTo(ax + gap - 10, ay - 3)
                p.close()
                c.drawPath(p, fill=1, stroke=0)


# ── Page template with footer ───────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    footer = "Gabriel Padilla — Thesis Methodology Documentation — Step 1.1"
    canvas.drawString(doc.leftMargin, 1.2 * cm, footer)
    canvas.drawRightString(W - doc.rightMargin, 1.2 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 1.5 * cm, W - doc.rightMargin, 1.5 * cm)
    canvas.restoreState()

def on_page_first(canvas, doc):
    # No footer on cover
    pass


# ── BUILD DOCUMENT ──────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUT, pagesize=A4,
    leftMargin=2.2*cm, rightMargin=2.2*cm,
    topMargin=2*cm,    bottomMargin=2.2*cm,
    title="Step 1.1 — Guardian News Corpus: Filtering & Preprocessing",
    author="Gabriel Padilla",
)

TW = W - 4.4 * cm   # text width

story = []

# ═══════════════════════════════════════════════════════════
# COVER PAGE
# ═══════════════════════════════════════════════════════════
story.append(CoverBlock(TW, 5.2 * cm))
story.append(sp(-5.6))   # overlap text onto block

cover_texts = [
    ("Step 1.1 — Guardian News Corpus", True,  15),
    ("Filtering & Preprocessing",       True,  18),
]
for txt, bold, sz in cover_texts:
    fn = "Helvetica-Bold" if bold else "Helvetica"
    story.append(Paragraph(txt, ParagraphStyle("cv", fontName=fn, fontSize=sz,
        textColor=WHITE, alignment=TA_CENTER, leading=sz*1.3, spaceAfter=3)))

story.append(sp(0.35))
story.append(Paragraph(
    "Methodology Documentation",
    ParagraphStyle("cvsub", fontName="Helvetica", fontSize=10,
        textColor=colors.HexColor("#93c5fd"), alignment=TA_CENTER, leading=14)
))
story.append(Paragraph(
    "Thesis: US Financial Narrative Transmission to Colombian Markets",
    ParagraphStyle("cvsub2", fontName="Helvetica-Oblique", fontSize=9.5,
        textColor=colors.HexColor("#bfdbfe"), alignment=TA_CENTER, leading=14)
))
story.append(sp(0.3))
story.append(Paragraph(
    f"Gabriel Padilla  ·  {date.today().strftime('%B %d, %Y')}",
    ParagraphStyle("cvmeta", fontName="Helvetica", fontSize=9,
        textColor=colors.HexColor("#bfdbfe"), alignment=TA_CENTER)
))
story.append(sp(0.6))

# Summary box
story.append(SummaryBox(TW, [
    ("CORPUS SUMMARY", True, 10),
    ("Input: 76,124 articles  →  Output: 17,808 articles  (23.4% retained)", False, 9.5),
]))
story.append(sp(0.5))

# Mini funnel
story.append(FunnelDiagram(TW))
story.append(sp(0.5))

story.append(Paragraph(
    "This document describes the three-stage pipeline used to extract a "
    "US-macro-relevant news corpus from 76,124 raw Guardian articles spanning "
    "2019–2025, for downstream FinBERT sentiment analysis.",
    ParagraphStyle("intro", fontName="Helvetica", fontSize=9.5,
        textColor=TEXT, leading=14, alignment=TA_JUSTIFY)
))

story.append(PageBreak())

# ═══════════════════════════════════════════════════════════
# SECTION 1 — Data Source
# ═══════════════════════════════════════════════════════════
story.append(Paragraph("1. Data Source", SEC_HDR))
story.append(sec_rule())
story.append(sp(0.1))

story.append(Paragraph("1.1 The Guardian API", SUBSEC_HDR))
story.append(Paragraph(
    "The Guardian is one of the world's largest English-language online news outlets, "
    "with dedicated coverage of US financial markets, Federal Reserve policy, and "
    "macroeconomic events. Its open content API provides structured, machine-readable "
    "access to the full archive of published articles including metadata, article body, "
    "and section classification.",
    BODY
))
story.append(Paragraph("Rationale for source selection:", BODY))
for b in [
    "<b>External perspective on US markets:</b> As a UK-based outlet with extensive "
    "US financial desk coverage, The Guardian provides a viewpoint independent of "
    "domestic US outlets, which may be subject to home-market biases.",
    "<b>Systematic API coverage:</b> Consistent, structured retrieval over 2019–2025 "
    "with no coverage gaps, enabling clean time-series construction.",
    "<b>Rich metadata:</b> Each article includes section classification, publication "
    "timestamp, word count, trail text, and full body text — enabling multi-field "
    "keyword filtering without requiring additional scraping.",
    "<b>Dedicated financial/economic coverage:</b> The <i>business</i> section provides "
    "persistent, high-frequency reporting on US macro events (Fed decisions, CPI releases, "
    "earnings seasons) with consistent editorial framing.",
    "<b>Limitation acknowledged:</b> Single-source corpus; UK editorial framing may "
    "introduce mild home-market emphasis (documented and partially mitigated in "
    "Stage C below).",
]:
    story.append(bullet(b))
story.append(sp(0.2))

story.append(Paragraph("1.2 Raw Dataset", SUBSEC_HDR))
story.append(Paragraph(
    "The raw dataset consists of <b>76,124 articles</b> collected via The Guardian "
    "Content API, covering January 2019 through December 2025. Each record contains "
    "the following fields:",
    BODY
))

col_fields = [
    ["id",                  "Unique article path identifier"],
    ["sectionId",           "Guardian section slug (e.g., business, us-news)"],
    ["webPublicationDate",  "ISO 8601 UTC timestamp of publication"],
    ["headline",            "Article headline text"],
    ["byline",              "Author attribution"],
    ["wordcount",           "Total article word count"],
    ["trailText",           "Article summary / teaser text"],
    ["bodyText",            "Full article body (plain text, stripped HTML)"],
    ["webUrl",              "Canonical article URL"],
    ["thumbnail",           "Thumbnail image URL (where available)"],
]
tbl_fields = [[Paragraph(r[0], CODE), Paragraph(r[1], BODY_SM)] for r in col_fields]
ft = Table([[Paragraph("Field", TH), Paragraph("Description", TH)]] + tbl_fields,
           colWidths=[4*cm, TW - 4*cm])
ft.setStyle(TableStyle([
    ("BACKGROUND",     (0, 0), (-1, 0),  ROWHEAD),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, ROWALT]),
    ("GRID",           (0, 0), (-1, -1), 0.4, BORDER),
    ("TOPPADDING",     (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
    ("LEFTPADDING",    (0, 0), (-1, -1), 6),
    ("RIGHTPADDING",   (0, 0), (-1, -1), 6),
    ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
]))
story.append(ft)
story.append(Paragraph("Table 1. Raw dataset field descriptions.", CAPTION))

# ═══════════════════════════════════════════════════════════
# SECTION 2 — Filtering Methodology
# ═══════════════════════════════════════════════════════════
story.append(Paragraph("2. Filtering Methodology", SEC_HDR))
story.append(sec_rule())
story.append(sp(0.1))
story.append(Paragraph(
    "Filtering was designed to extract articles with direct relevance to US macroeconomic "
    "conditions and financial market dynamics — the primary independent variable in the "
    "thesis transmission model. The pipeline proceeds in three sequential stages:",
    BODY
))

# Funnel summary table
funnel_rows = [
    ["Raw corpus",              "76,124", "100.0%",  "—"],
    ["After section + keyword", "20,002", "26.3%",   "56,122"],
    ["After UK noise removal",  "17,808", "23.4%",   "2,194"],
    ["FINAL CORPUS",            "17,808", "23.4%",   "58,316 total"],
]
fh_row = ["Stage", "Articles", "% of Raw", "Dropped"]
fdata = [[Paragraph(h, TH) for h in fh_row]]
for i, r in enumerate(funnel_rows):
    style = TDB if i == 3 else TD
    fdata.append([Paragraph(r[0], TDB if i == 3 else TDL),
                  Paragraph(r[1], style), Paragraph(r[2], style), Paragraph(r[3], style)])
funnel_tbl = Table(fdata, colWidths=[6.5*cm, 2.8*cm, 2.5*cm, 4.2*cm])
funnel_tbl.setStyle(TableStyle([
    ("BACKGROUND",  (0, 0), (-1, 0),  ROWHEAD),
    ("ROWBACKGROUNDS", (0,1),(-1,-2), [WHITE, ROWALT]),
    ("BACKGROUND",  (0, 4), (-1, 4),  LIGHTBLUE),
    ("GRID",        (0, 0), (-1, -1), 0.4, BORDER),
    ("TOPPADDING",  (0, 0), (-1, -1), 5),
    ("BOTTOMPADDING",(0,0), (-1,-1),  5),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING",(0, 0), (-1,-1),  6),
    ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
    ("FONTNAME",    (0, 4), (-1, 4),  "Helvetica-Bold"),
]))
story.append(funnel_tbl)
story.append(Paragraph("Table 2. Filtering funnel overview.", CAPTION))
story.append(sp(0.2))

# 2.1 Stage A
story.append(KeepTogether([
    Paragraph("2.1 Stage A — Section and Keyword Filter", SUBSEC_HDR),
    Paragraph(
        "The first stage applied two sequential filters: a section allowlist/blocklist "
        "and a two-tier keyword matching system.",
        BODY
    ),
]))

story.append(Paragraph("<b>Section Filter</b>", BODY))
sec_rows = [
    ["business",     "KEEP",      "Primary US financial market coverage"],
    ["money",        "KEEP",      "Consumer finance, investment, personal economy"],
    ["us-news",      "KEEP (strict)", "US domestic news — strong keywords only"],
    ["world",        "KEEP (strict)", "International news — strong keywords only"],
    ["technology",   "KEEP (strict)", "Tech sector — strong keywords only"],
    ["politics",     "KEEP (strict)", "Political economy — strong keywords only"],
    ["environment",  "KEEP (strict)", "Energy/climate — strong keywords only"],
    ["uk-news",      "HARD DROP", "UK domestic news — not relevant"],
    ["australia-news","HARD DROP","Australian domestic news — not relevant"],
    ["sport / film / music / lifestyle / …", "HARD DROP", "Entirely off-topic"],
]
sh = ["Section", "Decision", "Justification"]
sdata = [[Paragraph(h, TH) for h in sh]]
for r in sec_rows:
    color = TDL
    bg = None
    sdata.append([Paragraph(r[0], TDL), Paragraph(r[1], TD), Paragraph(r[2], TDL)])
stbl = Table(sdata, colWidths=[3.8*cm, 3.2*cm, TW - 7*cm])
stbl.setStyle(TableStyle([
    ("BACKGROUND",     (0, 0), (-1, 0),  ROWHEAD),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, ROWALT]),
    ("GRID",           (0, 0), (-1, -1), 0.4, BORDER),
    ("TOPPADDING",     (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
    ("LEFTPADDING",    (0, 0), (-1, -1), 6),
    ("RIGHTPADDING",   (0, 0), (-1, -1), 6),
    ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
]))
story.append(stbl)
story.append(Paragraph("Table 3. Section classification decisions.", CAPTION))
story.append(sp(0.15))

story.append(Paragraph("<b>Two-Tier Keyword System</b>", BODY))
story.append(Paragraph(
    "Keyword matching was performed on a concatenated search text comprising: "
    "<i>headline + trailText + first 2,000 characters of bodyText</i> "
    "(case-insensitive regex). Truncating the body to 2,000 characters balances "
    "efficiency with coverage, as US-macro context reliably appears in article leads.",
    BODY
))

story.append(Paragraph(
    "Strong keywords were grouped into six thematic categories:",
    BODY
))
kw_cats = [
    ("Monetary Policy & Fed",
     "federal reserve · the fed · fomc · fed funds · interest rate · "
     "rate hike · rate cut · quantitative easing · jay powell · jerome powell · janet yellen"),
    ("US Financial Markets",
     "s&p 500 · sp500 · dow jones · nasdaq · wall street · stock market · "
     "treasury yield · yield curve"),
    ("US Macro Indicators",
     "inflation · cpi · pce · unemployment rate · non-farm payroll · "
     "jobs report · us gdp · us economy · american economy"),
    ("Economic Conditions",
     "recession · stagflation · soft landing · stimulus · tax cut"),
    ("Banking & Fiscal Crises",
     "silicon valley bank · svb · bank run · banking crisis · fdic · debt ceiling"),
    ("Trade, Geopolitics & Commodities",
     "trade war · tariff · covid.*econom · pandemic.*market · "
     "ukraine.*(oil|gas|sanction|market) · opec · oil price · crude oil"),
]
for cat, kws in kw_cats:
    story.append(Paragraph(f"<b>{cat}:</b> <font color='#374151'>{kws}</font>", BODY_SM))

story.append(sp(0.1))
story.append(Paragraph(
    "<b>Soft keywords</b> (applied to <i>business</i> and <i>money</i> sections only): "
    "market · investor · shares · stocks · dollar · currency · economic growth · economy · gdp",
    BODY
))
story.append(Paragraph(
    "Application rule: for <i>business/money</i>, an article was retained if it matched "
    "<b>any</b> strong OR soft keyword. For all other kept sections (<i>us-news, world, "
    "technology, politics, environment</i>), an article was retained <b>only</b> if it "
    "matched a strong keyword. This asymmetry reflects that the business section "
    "covers specialised financial content where even generic market language signals relevance, "
    "while general-interest sections require an explicit US-macro anchor.",
    BODY
))
story.append(sp(0.1))
story.append(Paragraph("<b>Stage A Results:</b>", BODY))
stageA_rows = [
    ["business",  "22,209", "15,152", "68.2%"],
    ["us-news",   "20,480",  "2,444", "11.9%"],
    ["world",     "33,435",  "2,406",  "7.2%"],
    ["TOTAL",     "76,124", "20,002", "26.3%"],
]
story += make_table(
    ["Section", "Total in Section", "Articles Kept", "% Retained"],
    stageA_rows,
    [3.5*cm, 4*cm, 4*cm, 4.5*cm],
    caption="Table 4. Stage A results by section.",
)
story.append(Paragraph(
    "Filter reason breakdown: <b>14,341</b> articles matched a strong keyword; "
    "<b>5,661</b> were retained on soft keyword match only (business/money).",
    BODY_SM
))

# 2.2 Stage B
story.append(Paragraph("2.2 Stage B — Soft-Only Corpus Audit", SUBSEC_HDR))
story.append(Paragraph(
    "Before proceeding to the final corpus, the 5,661 soft-only articles were audited "
    "to assess their actual relevance to the thesis research question. The audit used "
    "two complementary methods:",
    BODY
))
for b in [
    "<b>Random headline inspection:</b> 30 articles were sampled at random (seed=42) "
    "and their headlines manually reviewed.",
    "<b>Word frequency analysis:</b> Top 20 most frequent words in soft-only headlines "
    "were computed after stopword removal.",
]:
    story.append(bullet(b))
story.append(sp(0.1))

# Finding box
finding_box = Table(
    [[Paragraph(
        "<b>Key Finding:</b> The top word in soft-only headlines was <b>\"uk\"</b> "
        "(1,299 occurrences), followed by <b>\"brexit\"</b> (243) and <b>\"bn\"</b> "
        "(British billions notation, 412). Manual review confirmed that approximately "
        "50–60% of soft-only articles were UK-domestic business stories "
        "(Deliveroo, Persimmon, Foxtons, Primark, ITV, Land Securities, British Business "
        "Bank, etc.) that had triggered on generic terms like \"market\", \"shares\", "
        "or \"economy\" with no US-macro content.",
        BODY_SM
    )]],
    colWidths=[TW]
)
finding_box.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,-1), ORANGELT),
    ("BOX",        (0,0), (-1,-1), 1, ORANGE),
    ("TOPPADDING", (0,0), (-1,-1), 8),
    ("BOTTOMPADDING",(0,0),(-1,-1),8),
    ("LEFTPADDING",(0,0), (-1,-1), 10),
    ("RIGHTPADDING",(0,0),(-1,-1), 10),
    ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
]))
story.append(finding_box)
story.append(sp(0.15))

story.append(Paragraph(
    "Three remediation options were evaluated:",
    BODY
))
opts = [
    ("Option 1 — Drop all soft-only articles",
     "Conservative. Eliminates all 5,661 articles. Loses genuinely relevant "
     "content (~40–50% of soft-only were substantive: Boeing, S&P downgrades, "
     "Google/Fitbit, Dollar General, COVID impact coverage)."),
    ("Option 2 — Apply targeted UK-noise secondary filter ✓ SELECTED",
     "Surgical. Drop only soft-only articles where headline or trailText matches "
     "a UK-domestic signal. Preserves international and genuinely US-relevant "
     "business coverage while removing the systematic bias."),
    ("Option 3 — Keep all soft-only articles",
     "Maximises recall but accepts 50–60% noise in the soft-only group, "
     "risking bias in downstream sentiment aggregation."),
]
for title, desc in opts:
    story.append(Paragraph(f"<b>{title}:</b> {desc}", BODY_SM))
story.append(sp(0.1))
story.append(Paragraph(
    "Option 2 was selected as it minimises information loss while addressing "
    "the documented systematic bias. The UK-noise filter was applied exclusively "
    "to the soft-only subgroup; strong-keyword articles were not affected.",
    BODY
))

# 2.3 Stage C
story.append(Paragraph("2.3 Stage C — UK Noise Removal", SUBSEC_HDR))
story.append(Paragraph(
    "A secondary regex filter was applied to the 5,661 soft-only articles. "
    "An article was dropped if its <i>headline + trailText</i> (not body) "
    "matched any of the following UK-domestic signals:",
    BODY
))

kw_tbl = Table(
    [[Paragraph(p, CODE) for p in [r"\\buk\\b", r"\\bbrexit\\b", r"\\bbritish\\b",
                                    r"\\bbritain\\b", r"\\bsterling\\b", r"\\bftse\\b"]]],
    colWidths=[TW/6]*6
)
kw_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0),(-1,-1), LIGHTGREY),
    ("BOX",        (0,0),(-1,-1), 0.5, BORDER),
    ("INNERGRID",  (0,0),(-1,-1), 0.3, BORDER),
    ("TOPPADDING", (0,0),(-1,-1), 5),
    ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ("ALIGN",      (0,0),(-1,-1), "CENTER"),
]))
story.append(kw_tbl)
story.append(sp(0.15))

story.append(Paragraph(
    "The filter targeted the <i>headline + trailText</i> field (not the full body) "
    "to avoid false positives: UK companies with international operations frequently "
    "mention US markets in their article bodies, and a body-level UK filter would "
    "have removed relevant content. Headline-level UK signals are a reliable proxy "
    "for UK-domestic editorial focus.",
    BODY
))
story.append(Paragraph(
    "<b>Strong-keyword articles were explicitly exempt.</b> An article matching "
    "\"Federal Reserve\" or \"S&P 500\" in the body — regardless of whether its "
    "headline also contains \"UK\" — is unambiguously relevant to US macro conditions "
    "and was retained unconditionally.",
    BODY
))

stageC_rows = [
    ["Soft-only before Stage C", "5,661"],
    ["Removed by UK-noise filter", "2,194"],
    ["Soft-only after Stage C", "3,467"],
    ["Strong-keyword articles (unchanged)", "14,341"],
    ["FINAL CORPUS", "17,808"],
]
sc_data = [[Paragraph("Category", TH), Paragraph("Articles", TH)]]
for i, r in enumerate(stageC_rows):
    s = TDB if i == 4 else TD
    sc_data.append([Paragraph(r[0], TDB if i==4 else TDL), Paragraph(r[1], s)])
sc_tbl = Table(sc_data, colWidths=[11*cm, 5*cm])
sc_tbl.setStyle(TableStyle([
    ("BACKGROUND",  (0,0), (-1,0),  ROWHEAD),
    ("ROWBACKGROUNDS",(0,1),(-1,-2),[WHITE, ROWALT]),
    ("BACKGROUND",  (0,5), (-1,5),  LIGHTBLUE),
    ("GRID",        (0,0), (-1,-1), 0.4, BORDER),
    ("TOPPADDING",  (0,0), (-1,-1), 5),
    ("BOTTOMPADDING",(0,0),(-1,-1), 5),
    ("LEFTPADDING", (0,0), (-1,-1), 6),
    ("RIGHTPADDING",(0,0),(-1,-1),  6),
    ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
]))
story.append(sc_tbl)
story.append(Paragraph("Table 5. Stage C results.", CAPTION))
story.append(sp(0.1))

story.append(Paragraph(
    "<b>Residual limitation:</b> The word \"australia\" appeared at rank 9 in "
    "the remaining soft-only headlines (102 occurrences). Given the small volume "
    "(102 out of 3,467 soft-only articles, or ~3%), an Australian-noise filter "
    "was evaluated but not applied, as the added complexity was not proportionate "
    "to the marginal gain. This is documented as a known minor limitation of "
    "the corpus.",
    BODY_SM
))

# ═══════════════════════════════════════════════════════════
# SECTION 3 — Results
# ═══════════════════════════════════════════════════════════
story.append(Paragraph("3. Results", SEC_HDR))
story.append(sec_rule())
story.append(sp(0.1))

story.append(Paragraph("3.1 Filter Reason Breakdown", SUBSEC_HDR))
story += make_table(
    ["Filter Reason", "Articles", "% of Final Corpus"],
    [
        ["Strong keyword match",       "14,341", "80.5%"],
        ["Soft keyword only (clean)",   "3,467",  "19.5%"],
        ["TOTAL",                      "17,808", "100.0%"],
    ],
    [7*cm, 4*cm, 5*cm],
    caption="Table 6. Final corpus composition by filter reason.",
)

story.append(Paragraph("3.2 Section Breakdown", SUBSEC_HDR))
story += make_table(
    ["Section", "Total Raw", "Kept", "% Retained"],
    [
        ["business",  "22,209", "12,958", "58.3%"],
        ["us-news",   "20,480",  "2,444", "11.9%"],
        ["world",     "33,435",  "2,406",  "7.2%"],
        ["TOTAL",     "76,124", "17,808", "23.4%"],
    ],
    [4.5*cm, 3.5*cm, 3.5*cm, 4.5*cm],
    caption="Table 7. Section breakdown of final corpus.",
    note="Stage A retained business/money articles on strong OR soft match; "
         "other sections required a strong keyword match."
)

story.append(Paragraph("3.3 Annual Distribution", SUBSEC_HDR))
year_rows = [
    ["2019", "2,016", "Baseline year; US-China trade war escalation"],
    ["2020", "2,772", "COVID-19 market crash (Mar 2020); Fed emergency rate cuts; CARES Act"],
    ["2021", "2,160", "Economic recovery; inflation re-emergence; tapering debate"],
    ["2022", "3,164", "Russia-Ukraine invasion (Feb 2022); fastest Fed rate-hike cycle since 1980s"],
    ["2023", "2,534", "SVB / regional banking crisis (Mar 2023); inflation normalization"],
    ["2024", "2,294", "Monetary policy normalization; Fed pivot expectations"],
    ["2025", "2,868", "Ongoing macro adjustment; AI-driven market dynamics"],
]
yr_data = [[Paragraph(h, TH) for h in ["Year", "Articles", "Key Events / Context"]]]
for i, r in enumerate(year_rows):
    bg = ROWALT if i % 2 else WHITE
    yr_data.append([Paragraph(r[0], TDB), Paragraph(r[1], TD), Paragraph(r[2], TDL)])
yr_tbl = Table(yr_data, colWidths=[1.8*cm, 2.5*cm, TW - 4.3*cm])
yr_tbl.setStyle(TableStyle([
    ("BACKGROUND",     (0,0), (-1,0),  ROWHEAD),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, ROWALT]),
    ("GRID",           (0,0), (-1,-1), 0.4, BORDER),
    ("TOPPADDING",     (0,0), (-1,-1), 5),
    ("BOTTOMPADDING",  (0,0), (-1,-1), 5),
    ("LEFTPADDING",    (0,0), (-1,-1), 6),
    ("RIGHTPADDING",   (0,0), (-1,-1), 6),
    ("VALIGN",         (0,0), (-1,-1), "MIDDLE"),
]))
story.append(yr_tbl)
story.append(Paragraph("Table 8. Annual article distribution with macro event context.", CAPTION))

# ═══════════════════════════════════════════════════════════
# SECTION 4 — Corpus Validation
# ═══════════════════════════════════════════════════════════
story.append(Paragraph("4. Corpus Validation", SEC_HDR))
story.append(sec_rule())
story.append(sp(0.1))

val_points = [
    ("<b>Macro-event alignment:</b> The two highest-volume years are 2020 (COVID-19 "
     "crash) and 2022 (Ukraine invasion + Fed rate-hike cycle). This is the expected "
     "pattern: genuine US-macro stress events generate more relevant news coverage, "
     "confirming the filter captures signal rather than noise.",
     ),
    ("<b>Volume desirability during stress periods:</b> For the thesis transmission "
     "model, elevated article counts precisely during crisis periods is "
     "methodologically advantageous — it means the NLP sentiment signal will be "
     "most dense exactly when Colombian market reactions are hypothesised to be "
     "strongest.",
     ),
    ("<b>Temporal coverage:</b> Seven complete calendar years with consistent "
     "daily publishing cadence provide sufficient time-series depth for the "
     "VAR / event-study econometric framework.",
     ),
    ("<b>Aggregation density:</b> 17,808 articles over ~1,827 trading days "
     "yields an average of approximately <b>9.7 articles per trading day</b>, "
     "sufficient for robust daily sentiment aggregation via FinBERT.",
     ),
    ("<b>Section balance:</b> The business section dominates (72.8% of corpus), "
     "as expected for a US-macro filter. The us-news (13.7%) and world (13.5%) "
     "contributions reflect geopolitical events with direct market implications "
     "(trade wars, Ukraine, COVID policy responses).",
     ),
]
for b in val_points:
    story.append(bullet(b))

# ═══════════════════════════════════════════════════════════
# SECTION 5 — Output Files
# ═══════════════════════════════════════════════════════════
story.append(Paragraph("5. Output Files", SEC_HDR))
story.append(sec_rule())
story.append(sp(0.1))
story.append(Paragraph(
    "All files are saved in <code>Data Clean &amp; Preprocessing/</code>.",
    BODY
))

files_rows = [
    ["filter_guardian.py",          "Reproducible main filtering script (Stage A + C)",        "—"],
    ["audit_soft_only.py",          "Soft-only audit script (Stage B analysis)",                "—"],
    ["corpus_filtered_tagged.csv",  "Intermediate corpus with filter_reason column",            "20,002 rows"],
    ["corpus_filtered.csv",         "Final clean corpus (post-UK-noise removal)",               "17,808 rows"],
    ["filtering_report.txt",        "Quantitative filtering summary with section/year stats",   "—"],
    ["soft_only_sample.txt",        "Audit: 30 random headlines + top-20 word frequencies",     "—"],
    ["step_1_1_methodology_report.pdf", "This document",                                        "—"],
]
story += make_table(
    ["File", "Description", "Size"],
    files_rows,
    [5.5*cm, 8*cm, 2.5*cm],
    caption="Table 9. Output files generated by Step 1.1.",
)

# ═══════════════════════════════════════════════════════════
# SECTION 6 — Next Steps
# ═══════════════════════════════════════════════════════════
story.append(Paragraph("6. Next Steps", SEC_HDR))
story.append(sec_rule())
story.append(sp(0.1))

steps = [
    ("<b>Step 1.2 — Deduplication and bodyText Cleaning:</b> "
     "Identify and remove duplicate articles (same story, multiple editions); "
     "strip residual HTML tags, boilerplate navigation text, and Guardian-specific "
     "footer strings from bodyText before NLP ingestion.",
     ),
    ("<b>Step 2.1 — FinBERT Sentiment Scoring Pipeline Setup:</b> "
     "Configure the ProsusAI/FinBERT model (fine-tuned BERT for financial text) "
     "for batch inference on the 17,808-article corpus. Output: per-article "
     "sentiment scores (positive/negative/neutral) aggregated to daily frequency "
     "for alignment with Colombian and US market time series.",
     ),
]
for b in steps:
    story.append(bullet(b))

story.append(sp(0.3))
story.append(thin_rule())
story.append(sp(0.1))
story.append(Paragraph(
    f"Document generated: {date.today().strftime('%B %d, %Y')} · "
    "Gabriel Padilla · Undergraduate Thesis · "
    "US Financial Narrative Transmission to Colombian Markets",
    NOTE
))

# ── Build PDF ───────────────────────────────────────────────────────────────
doc.build(
    story,
    onFirstPage=on_page_first,
    onLaterPages=on_page,
)
print(f"PDF saved → {OUT}")
