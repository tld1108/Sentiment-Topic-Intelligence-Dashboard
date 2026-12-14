---
title: VoC Sentiment & Topic Intelligence
emoji: 🛰️
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: 1.53.1
app_file: app.py
pinned: false
license: mit
---

# Voice of Customer (VoC) — Sentiment & Topic Intelligence Dashboard

Turn raw Indonesian e-commerce reviews into a prioritized customer-experience action plan.
This project combines **IndoRoBERTa sentiment classification**, a **business complaint taxonomy**,
**TF-IDF topic mining**, and a **SaaS-style Streamlit dashboard** backed by SQLite.

> **Demo snapshot:** 360 synthetic reviews · 245 positive (68.1%) · 26 neutral (7.2%) ·
> 89 negative (24.7%) · average rating 3.73 · top pain point **Logistik & Pengiriman**.

---

## Table of contents

- [Why this project](#why-this-project)
- [What the dashboard does](#what-the-dashboard-does)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Quickstart](#quickstart)
- [Using your own CSV](#using-your-own-csv)
- [Deployment](#deployment)
- [Model & inference details](#model--inference-details)
- [Business recommendations](#business-recommendations)
- [Reproducibility](#reproducibility)
- [Limitations & next steps](#limitations--next-steps)
- [Credits](#credits)

---

## Why this project

E-commerce teams collect thousands of reviews but rarely turn them into decisions. Star ratings
say *that* customers are unhappy; they do not say *why*, *where*, or *what to fix first*.

This dashboard answers four operational questions in one screen:

1. **How are customers feeling right now?** — sentiment mix and negative-rate trend.
2. **Where are the problems concentrated?** — sentiment by product category.
3. **What exactly are customers complaining about?** — negative bigram/trigram root causes.
4. **What should the business do next?** — owner, timeline, KPI, and expected impact per playbook.

The project is intentionally end-to-end: a reproducible ETL pipeline builds the database,
and the Streamlit app is read-only against that database (plus an optional CSV sandbox).

---

## What the dashboard does

### 01 · Executive overview
Four KPI cards, each with context:

| KPI | What it shows |
|---|---|
| **Total ulasan teranalisis** | Filtered review volume + 30-day volume delta |
| **Tingkat keluhan** | Negative share + delta vs the previous 30 days |
| **Rata-rata rating** | Mean star rating + 30-day delta |
| **Top pain point** | Largest complaint category + count/share of negatives |

### 02 · Diagnostic analytics
- **Sentiment & volume trend** — stacked areas for positive/neutral/negative volume with a
  negative-rate line; switch between weekly and daily granularity.
- **Sentiment by category** — 100% stacked bars or absolute counts, sorted by negative volume.
- **Root-cause n-grams** — top negative bigrams/trigrams mined with TF-IDF and ranked by review
  coverage.
- **Complaint distribution** — negative reviews mapped to five business categories plus `Lainnya`.

### 03 · Action center
An automated recommendation engine selects the highest-impact complaint category and renders a
playbook: diagnosis, three concrete actions, owner, timeline, expected impact, and KPI. Secondary
categories are shown as compact playbook cards.

### 04 · AI workbench
- **Live IndoBERT Tester** — paste any Indonesian review, run the transformer, and see:
  sentiment badge, confidence gauge, probability bars, auto-detected complaint category,
  matched keywords, and normalized text.
- **Data Explorer** — filterable table with colored sentiment/complaint badges, per-row confidence,
  keyword signals, and a one-click CSV export of the exact filtered view.

### Global controls
- Date range (defaults to the full 90-day window)
- Product-category multiselect
- Sentiment multiselect (positive / neutral / negative)
- Rating range slider and free-text search
- CSV upload with schema validation, preview, and template download

---

## Architecture

```text
┌──────────────────────────────┐
│ Raw input                     │
│ • 360 synthetic reviews       │
│ • or uploaded CSV             │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ Text preparation              │
│ • HTML/URL/emoji cleanup      │
│ • punctuation preserved       │
│ • slang & abbreviation map    │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐        ┌──────────────────────────────┐
│ IndoRoBERTa inference         │        │ Business complaint taxonomy   │
│ w11wo/indonesian-roberta-...  │        │ weighted regex rules per      │
│ 3-class + confidence          │        │ category + keyword evidence   │
└──────────────┬───────────────┘        └──────────────┬───────────────┘
               │                                       │
               └──────────────┬────────────────────────┘
                              ▼
               ┌──────────────────────────────┐
               │ TF-IDF topic mining            │
               │ clause-aware 2–3 grams         │
               │ noise filtering + ranking      │
               └──────────────┬───────────────┘
                              ▼
               ┌──────────────────────────────┐
               │ SQLite: data/voc_analytics.db  │
               │ processed_reviews              │
               │ negative_ngrams                │
               │ pipeline_runs                  │
               └──────────────┬───────────────┘
                              ▼
               ┌──────────────────────────────┐
               │ Streamlit + Plotly             │
               │ KPIs · charts · playbooks      │
               │ live tester · explorer         │
               └──────────────────────────────┘
```

---

## Project structure

```text
.
├── app.py                        # Streamlit dashboard (UI, charts, playbooks, live tester)
├── requirements.txt              # Pinned runtime dependencies
├── README.md
├── .streamlit/
│   └── config.toml               # Light theme, headless server defaults
├── data/
│   ├── voc_analytics.db          # Pre-populated SQLite analytics database
│   └── sample_reviews.csv        # 360-row synthetic review dataset
└── src/
    ├── __init__.py
    ├── config.py                 # Paths, model name, categories, palette, defaults
    ├── text_processing.py        # Cleaning, slang map, complaint rules, n-gram mining
    ├── sentiment.py              # SentimentEngine (transformer + lexicon fallback)
    ├── database.py               # Cached SQLite loaders and database overview
    └── etl_and_inference.py      # Synthetic generator, CSV validation, ETL CLI
```

---

## Dataset

### Included synthetic dataset
The ETL generates **360 realistic Indonesian e-commerce reviews** when no input file is supplied.

- **Categories:** Elektronik, Fashion, Skincare, Rumah Tangga
- **Products:** 5+ realistic SKUs per category (e.g., TWS earbuds, linen dress, niacinamide serum)
- **Date range:** the last 90 days relative to the ETL run
- **Ratings:** 1–5 stars with a realistic distribution and more weight on recent days
- **Language:** informal Indonesian with slang/abbreviations (`udh`, `gak`, `bgt`, `dianter`, `ori`)
- **Story:** a deliberate mild increase in recent logistics complaints so the dashboard has a
  coherent, business-relevant narrative

The generator is seeded (`RANDOM_SEED = 42`) for reproducible demo data. Factual 3-star reviews
(e.g., “Berat produk 500 gram.”) keep the neutral class populated, while mixed 3-star reviews add
natural ambiguity.

### Optional input
The ETL also accepts any CSV with a review-text column:

```bash
python src/etl_and_inference.py --input data/sample_reviews.csv
python src/etl_and_inference.py --input my_reviews.csv --limit 5000 --db data/voc_analytics.db
```

Column aliases are handled automatically (`text`, `review`, `ulasan`, `komentar`, `isi_ulasan`,
`rating`, `bintang`, `tanggal`, `created_at`, `kategori`, `produk`, `review_id`, etc.).

---

## Methodology

### 1. Text cleaning
`clean_text()` performs HTML unescaping, URL/mention/hashtag removal, emoji stripping, lowercasing,
Unicode punctuation normalization, repeated-character collapsing (`kerenNNN` → `keren`), and
whitespace cleanup. **Sentence punctuation is preserved** because it carries sentiment intensity
and clause boundaries used later by topic mining.

`normalize_slang()` expands common Indonesian informal forms (`gak` → `tidak`, `udh` → `sudah`,
`dianter` → `diantar`, `bgt` → `banget`, `ori` → `original`, etc.) with a phrase map first, then
token-level mapping.

### 2. Sentiment inference
- Model: [`w11wo/indonesian-roberta-base-sentiment-classifier`](https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier)
- Architecture: IndoRoBERTa base, 3-class sequence classification
- Labels: `positive`, `neutral`, `negative`
- Max length: 160 tokens; batch size: 16
- Outputs: label, confidence, and full per-class probability distribution

Inference runs on CPU by default, uses CUDA/MPS when available, and is wrapped in
`@st.cache_resource` so the model loads only once per dashboard session. A transparent
lexicon fallback keeps the app usable if the transformer cannot be downloaded; the active
backend is always shown in the UI and pipeline metadata.

### 3. Complaint taxonomy
Negative reviews are mapped to business categories with weighted regex rules and diminishing
returns for repeated mentions:

| Category | Example signals |
|---|---|
| **Logistik & Pengiriman** | belum sampai, kurir salah alamat, resi tidak update, paket nyangkut |
| **Kualitas Produk** | rusak, tidak berfungsi, bahan tipis, jahitan lepas, ukuran mismatch |
| **Kemasan & Kerusakan** | kemasan penyok, segel lepas, bubble wrap minim, bocor |
| **Layanan Pelanggan** | admin tidak membalas, refund dipersulit, CS cuek, klaim garansi berbelit |
| **Harga & Promo** | harga naik mendadak, voucher gagal, biaya tambahan, promo tidak transparan |
| **Lainnya** | no rule reached the evidence threshold |

Each row stores the category, matched keyword signals, and an evidence score.

### 4. Root-cause topic mining
`extract_negative_ngrams()`:

1. Cleans and normalizes each negative review.
2. Splits text into clauses at punctuation and conjunctions so phrases never span separate ideas.
3. Removes only light fillers (`sudah`, `cuma`, `banget`, numbers) while keeping negations and
   prepositions.
4. Generates bigrams and trigrams, then filters boilerplate closings (`kapok belanja`,
   `semoga solusi cepat`), city names, generic sentiment words, and phrases without an operational
   cue.
5. Scores candidates with sublinear TF-IDF and ranks by **review coverage** (document frequency).
6. Collapses nested/overlapping variants so the chart shows one representative per issue family.

The pipeline writes the top 25 phrases to `negative_ngrams`; the app recomputes the top 12 for the
active filter (bounded to reviews with rating ≤ 2 when available, to keep ambiguous 3-star reviews
from polluting root causes).

### 5. Recommendation engine
Each complaint category has a playbook with:
- a diagnostic headline,
- three concrete actions,
- an owning team,
- a delivery timeline,
- an estimated impact range,
- a measurable KPI.

The app selects the category with the most negative reviews in the active filter and shows the
remaining categories as compact recommendations.

---

## Quickstart

### Prerequisites
- Python **3.11+** (tested on 3.11.9, Windows)
- ~1.2 GB free disk space for Python packages + the transformer weights
- Internet access on the first run (model download)

### 1. Install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Build the analytics database

```bash
python src/etl_and_inference.py
```

This command:
- generates or loads reviews,
- writes `data/sample_reviews.csv` when synthetic data is used,
- runs IndoRoBERTa inference,
- extracts complaint categories and n-grams,
- writes `data/voc_analytics.db`.

Expected runtime on a modern CPU: **~45–60 seconds** after the model is cached
(the first download can take several minutes). The database is already included in this
repository, so this step is optional for a quick look.

### 3. Run the dashboard

```bash
streamlit run app.py
```

Open <http://localhost:8501>. The first page load downloads/loads the model; subsequent
interactions reuse the cached engine.

### 4. (Optional) Refresh with your own data

```bash
python src/etl_and_inference.py --input my_reviews.csv --db data/voc_analytics.db
streamlit run app.py
```

---

## Using your own CSV

The interactive uploader accepts a CSV up to **500 rows** for responsive in-browser inference.
For larger files, use the CLI ETL above.

### Required column (any one alias)

`review_text`, `text`, `review`, `review_content`, `content`, `ulasan`, `komentar`, `isi_ulasan`

### Optional columns

| Canonical field | Accepted aliases |
|---|---|
| `rating` | `rating`, `score`, `stars`, `bintang`, `nilai` |
| `review_date` | `review_date`, `date`, `tanggal`, `created_at`, `timestamp` |
| `category` | `category`, `kategori`, `product_category`, `vertical` |
| `product_name` | `product_name`, `product`, `produk`, `item`, `nama_produk` |
| `review_uid` | `review_uid`, `id`, `review_id`, `order_id` |

Missing optional values are filled safely (`rating` → blank/NaN, `category` → `Lainnya`,
`product_name` → `Produk`, date → today). Duplicate or empty review IDs are repaired automatically,
and empty review texts are dropped with a validation message.

A starter file is available from the sidebar: **“Unduh template CSV”**.

---

## Deployment

### Hugging Face Spaces (recommended)

1. Create a new **Streamlit** Space.
2. Upload the repository contents, including `data/voc_analytics.db` and `data/sample_reviews.csv`.
3. Keep the YAML frontmatter at the top of this README:
   ```yaml
   sdk: streamlit
   sdk_version: 1.53.1
   app_file: app.py
   ```
4. The Space installs `requirements.txt` automatically. The first build downloads the model;
   CPU inference is sufficient for the demo.
5. If the model download is rate-limited, add an `HF_TOKEN` secret in Space settings.

**Tip:** commit the pre-built SQLite database so the app renders immediately without running the
ETL during the Space build.

### Streamlit Community Cloud

1. Push the project to GitHub.
2. Create an app pointing to `app.py`.
3. Select Python 3.11 and deploy. The included database and requirements are sufficient.

### Environment notes
- On Windows, `src/sentiment.py` sets `HF_HUB_DISABLE_SYMLINKS=1` to avoid `WinError 1314`.
- The app uses `@st.cache_data` for SQLite reads and `@st.cache_resource` for the model.
- `.streamlit/config.toml` sets a light theme and disables usage stats.

---

## Model & inference details

| Item | Value |
|---|---|
| Checkpoint | `w11wo/indonesian-roberta-base-sentiment-classifier` |
| Task | 3-class sentiment classification |
| Labels | `positive` (0), `neutral` (1), `negative` (2) |
| Max sequence length | 160 |
| Batch size (ETL) | 16 |
| Device | CPU by default; CUDA/MPS when available |
| Fallback | Weighted Indonesian lexicon with negation/intensifier handling |
| Backend reporting | UI badge + `pipeline_runs.inference_backend` |

The engine maps arbitrary checkpoint label indices to canonical labels by reading `id2label` and
falling back to the known label order. Empty inputs return a neutral, low-confidence result.

---

## Business recommendations

The demo data produces a clear primary story: **logistics is the largest complaint category**.
The action center therefore recommends:

- auditing courier on-time performance and stale-package handling,
- proactive SLA-risk notifications with shipping-cost compensation,
- a daily sweep for packages without tracking updates for 48+ hours.

Each recommendation includes an owner (`Operations & Supply Chain`), a 7–14 day timeline,
an estimated 25–35% reduction in logistics tickets, and an `On-time delivery ≥ 95%` KPI.
Other categories have equivalent playbooks for QA, fulfillment, customer experience, and pricing.

---

## Reproducibility

- Synthetic seed: `42`
- Default synthetic size: `360`
- Date window: last 90 days relative to the ETL run
- Tested stack: Python 3.11.9, Streamlit 1.53.1, pandas 2.3.3, NumPy 2.3.5,
  scikit-learn 1.8.0, Plotly 6.9.0, PyTorch 2.10.0, Transformers 5.0.0
- Database schema:
  - `processed_reviews` — one row per review with text, metadata, sentiment, probabilities,
    complaint category, and keyword evidence
  - `negative_ngrams` — ranked TF-IDF topic phrases
  - `pipeline_runs` — audit trail of ETL runs and aggregate metrics

---

## Limitations & next steps

**Data**
- The included dataset is **synthetic** and template-generated; it is designed for a convincing
  demo, not for claims about a real marketplace.
- Relative dates mean the 90-day window shifts each time the ETL runs.

**Model**
- The checkpoint was not fine-tuned on this exact e-commerce domain. It is confident and useful,
  but the neutral class is sparsely activated on short, opinionated reviews. Factual 3-star
  reviews were added to keep the class represented.
- Confidence scores are model softmax outputs, not calibrated probabilities.
- The model classifies whole reviews; it does not perform aspect-level sentiment per product
  attribute.

**NLP pipeline**
- Complaint categories are rule-based and Indonesian-keyword dependent; some reviews still land
  in `Lainnya`.
- TF-IDF phrases are surface forms, not semantic clusters. They are intentionally transparent and
  cheap to run, but a neural topic model (BERTopic) would generalize better.
- The live tester is capped at 500 rows for uploaded CSVs to keep the UI responsive.

**Product**
- No authentication, multi-tenancy, scheduled ingestion, or alerting yet.
- CSV is the only batch input format.
- The dashboard is Bahasa Indonesia/English mixed by design for an Indonesian analytics team.

**Suggested next steps**
1. Fine-tune or calibrate the sentiment model on labeled marketplace reviews.
2. Add aspect-based sentiment (delivery, packaging, product quality, service).
3. Replace/augment TF-IDF with BERTopic or embedding-based clustering.
4. Add scheduled ETL, warehouse sync, and Slack/email alerts for negative-rate spikes.
5. Add LLM-generated executive summaries with citation links back to source reviews.

---

## Credits

- Sentiment model: [w11wo/indonesian-roberta-base-sentiment-classifier](https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier)
- Dashboard: [Streamlit](https://streamlit.io/) + [Plotly](https://plotly.com/python/)
- NLP utilities: [scikit-learn](https://scikit-learn.org/) TF-IDF / count vectorizers
- Dataset: synthetic, generated by this repository for demonstration purposes

If you use this project, please credit the model authors and keep the synthetic-data caveat visible.
