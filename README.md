# US Financial Narrative Transmission to Colombian Markets

*Undergraduate thesis — Universidad de los Andes, Department of Systems and Computing Engineering, 2026*

Quantifying how US financial narratives — Guardian news coverage and FOMC communications — transmit risk to Colombian equity, FX, and volatility markets through a five-model econometric pipeline built on a custom FinBERT sentiment indicator.

**Author:** Gabriel Padilla
**Advisor:** Prof. Rubén Manrique
**Period covered:** 2019 — 2025 (1,760 NYSE trading days)

---

## Headline Findings

The thesis recovers five empirical results, each tied to a specific test in the econometric chapter and verified under three independent robustness perturbations.

1. **Sentiment does not predict next-day returns.** Granger causality returns null at every lag for every sentiment variable against `sp500_ret` and `colcap_ret`. Consistent with semi-strong market efficiency on the daily frequency.

2. **Sentiment moves with returns contemporaneously.** Pearson r = +0.078 (p = 0.001) over the full sample; rolling correlation peaks at r = +0.459 during the COVID anticipation window of February 2020.

3. **Sentiment enters the conditional variance of returns.** GARCH-X recovers γ = −0.117 (p = 0.022) on `sent_mean` and γ = +0.766 (p = 0.006) on FOMC hawkishness. The sentiment signal survives the addition of `vix_change` to the variance equation (p = 0.072) even though the VIX dominates the AIC by 231 points — FinBERT extracts information the option surface does not fully price in.

4. **Transmission to Colombia is structurally asymmetric.** Negative US shocks transmit 2.46× as much as positive shocks on the equity channel (Wald p = 0.047), 1.61× on the VIX channel (p = 0.033), 2.19× on the FX channel (p = 0.089). The SVB event study delivers the most extreme case: a −0.6% US move generated a −9.3% cumulative abnormal return on the COLCAP — a **17× amplification**.

5. **The sentiment channel is state-contingent.** The sentiment-volatility link is 9× stronger in crisis windows than in tranquil periods (p = 0.009 vs 0.411); FEVD share rises from 0.17% to 2.15%.

The bilateral US–Colombia equity correlation across the full sample is r = +0.408, peaking at r = +0.756 during COVID.

---

## Pipeline

```
                     ┌─────────────────────┐
                     │  Guardian Content    │
                     │  API — 17,716 arts.  │
                     └──────────┬───────────┘
                                │
                     ┌─────────────────────┐         ┌────────────────────────┐
                     │  FOMC Statements +   │         │  Yahoo Finance / FRED  │
                     │  Minutes — 6,134 §§  │         │  Market & macro data   │
                     └──────────┬───────────┘         └───────────┬────────────┘
                                │                                  │
                                ▼                                  │
                ┌────────────────────────────────┐                 │
                │  FinBERT (ProsusAI)             │                │
                │  Sliding window 512/384/128     │                │
                │  Positional weights 0.40 → 0.01 │                │
                └────────────────┬────────────────┘                │
                                 │                                  │
                                 ▼                                  ▼
                     ┌─────────────────────────────────────────────────┐
                     │  Calendar alignment — 1,760 NYSE trading days   │
                     │  master_sentiment_daily.csv  (1,760 × 56)       │
                     └───────────────────────┬─────────────────────────┘
                                             │
                                             ▼
                     ┌─────────────────────────────────────────────────┐
                     │  Variable screening                              │
                     │  ADF + KPSS · Correlation · Granger · VIF        │
                     │  master_dataset_final.csv  (52 columns)          │
                     └───────────────────────┬─────────────────────────┘
                                             │
                                             ▼
                     ┌─────────────────────────────────────────────────┐
                     │  Five-model econometric pipeline                 │
                     │  OLS (HAC) · VAR · GARCH-X · Event Study ·       │
                     │  Asymmetric Transmission                         │
                     └─────────────────────────────────────────────────┘
```

---

## The Five Econometric Models

| Model | Role | Headline result |
|-------|------|-----------------|
| **OLS with HAC errors** | Test sentiment in the conditional mean of US returns | Null on direction. VIX dominates. Establishes that sentiment is not a return predictor. |
| **Quadrivariate VAR** | Dynamic US → Colombia transmission | `sp500_ret` Granger-causes `colcap_ret` (χ² = 18.96, p < 0.001). US shocks account for 19.5% of Colombian FEVD at the 10-day horizon. |
| **GARCH-X (Student-t)** | Locate sentiment in the conditional variance | `sent_mean` γ = −0.117 (p = 0.022); FOMC hawkishness γ = +0.766 (p = 0.006); full spec best AIC. |
| **Event study** | Test amplification on specific stress episodes | SVB collapse: 17.02× amplification ratio. COVID: 1.50×. Fed pivot: 0.60× (attenuation of positive shock). |
| **Asymmetric transmission** | Reject symmetry on the full sample | Equity 2.46× (p = 0.047), VIX 1.61× (p = 0.033), FX 2.19× (p = 0.089). |

---

## Contributions

The thesis defends two contributions, both framed narrowly to match what the data supports.

**Methodological.** A sentiment indicator built from unstructured financial press, processed through a domain-specific financial language model (FinBERT), carries information about market risk that the VIX option surface does not fully absorb. The augmented GARCH-X test is the cleanest statement of this: with `vix_change` in the variance equation, the AIC drops by 231 points (the VIX does its job), yet `sent_mean` survives at p = 0.072 with the correct sign. The two indicators are complementary rather than substitutes.

**Empirical.** Formal quantification of the asymmetric transmission of US shocks to the Colombian market, recovered through three independent tests that converge on the same answer: 2.46× on the equity channel, 1.61× on the VIX channel, 17× on the SVB event study. The existence of asymmetric transmission was known qualitatively across many country pairs; the thesis adds the magnitude on the US–Colombia pair over the 2019–2025 window.

---

## Repository Structure

```
us-narrative-transmission-colombia/
│
├── notebooks/              Colab notebooks, numbered by phase
│   ├── 01_guardian_scraping.ipynb
│   ├── 02_fomc_scraping.ipynb
│   ├── 03_finbert_guardian.ipynb
│   ├── 04_finbert_fomc.ipynb
│   ├── 05_calendar_construction.ipynb
│   ├── 06_sentiment_aggregation.ipynb
│   └── 07_master_dataset.ipynb
│
├── src/                    Reusable Python modules
│   ├── scraping/           Guardian API + FOMC web scraping
│   ├── sentiment/          FinBERT pipeline, sliding-window logic
│   ├── data_processing/    Calendar alignment, daily aggregation
│   └── utils/              Shared helpers
│
├── data/
│   ├── processed/          Final analytical files (tracked)
│   │   ├── calendar_master.csv         (1,760 × 37)
│   │   ├── master_sentiment_daily.csv  (1,760 × 56)
│   │   └── master_dataset_final.csv    (52 columns)
│   ├── raw/                Not tracked — see data/README.md
│   └── external/           Not tracked
│
├── reports/                Phase-by-phase PDF reports
├── thesis/                 LaTeX source, figures, bibliography
└── docs/                   Methodology notes, data dictionary
```

---

## Data

**Tracked in the repo (`data/processed/`):**
- `calendar_master.csv` — 1,760 NYSE trading days × 37 market and macro columns. The temporal spine of the analysis.
- `master_sentiment_daily.csv` — 1,760 × 56. Calendar joined with 19 daily sentiment variables aggregated from Guardian articles and FOMC paragraphs.
- `master_dataset_final.csv` — 52 columns. Output of the four-screen Phase 3 variable selection (ADF + KPSS stationarity, correlation analysis, Granger causality, VIF). Input to all five econometric models.

**Not tracked:**
- Raw Guardian articles (17,716 documents) — Guardian API terms of service.
- Raw FOMC documents (118 documents, 6,134 paragraphs after segmentation) — sources are public; the scraping notebooks reproduce them.
- FinBERT model weights — pulled from Hugging Face (`ProsusAI/finbert`) at runtime.

A full data dictionary lives at `docs/data_dictionary.md`.

---

## Technical Stack

- **Language model:** ProsusAI/FinBERT (BERT-base fine-tuned on Financial PhraseBank), via Hugging Face Transformers.
- **Compute:** Google Colab T4 GPU (16 GB), batch size 32. Sliding-window inference for articles exceeding the 512-token limit, with positional weights 0.40 / 0.25 / 0.15 / 0.10 / 0.05 / 0.03 / 0.01 / 0.01 anchored on the lead.
- **Econometrics:** `statsmodels` (OLS-HAC, VAR), `arch` (GARCH-X with Student-t innovations), custom event-study and asymmetric-transmission code.
- **Data:** Guardian Content API, FOMC public archive, Yahoo Finance, FRED, Banco de la República.
- **Document:** LaTeX (pdfTeX, three-pass compilation).

Versions are pinned in `requirements.txt`.

---

## Thesis Document

The compiled PDF lives at [`thesis/main.pdf`](thesis/main.pdf) once built from the LaTeX source. The document is 159 pages organized into nine chapters: introduction, theoretical framework, research design, methodology (four phases), preliminary analysis, econometric results, robustness, discussion, and conclusions.

#TODO despues de las correciones subirlo
---

## Limitations and Scope

The thesis is precise about what it does not claim. Three limitations are worth stating up front:

- **Liquidity is not modeled directly.** The dataset does not include bid-ask spreads or trading-volume data for the COLCAP. The liquidity channel is inferred from its indirect manifestation in return volatility. A liquidity-augmented specification is the fourth item on the future research agenda.
- **Social media was dropped.** The Twitter/X API access restrictions made systematic collection during the 2019–2025 window infeasible. The financial-press component (Guardian) and institutional-communications component (FOMC) carry the textual side of the analysis alone.
- **Anglophone narrative only.** The sentiment indicator measures English-language financial press. Whether Spanish-language Colombian coverage (El Tiempo, Portafolio, La República) carries an independent signal is the second item on the future research agenda.

Section 8.5 of the thesis documents the full set.

---

## Citation

If this work is useful to your research, please cite:

```
Padilla, G. (2026). US Financial Narrative Transmission to Colombian Markets.
Undergraduate thesis, Universidad de los Andes, Department of Systems
and Computing Engineering. Advisor: Prof. Rubén Manrique.
```

---

## License

Code in this repository is released under the MIT License (see `LICENSE`). The thesis document itself is © 2026 Gabriel Padilla; please cite it if quoted or referenced.

---

## Contact

Gabriel Padilla — Universidad de los Andes
For questions about the methodology or replication: open an issue on this repository.