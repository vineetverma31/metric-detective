# Metric Detective

**An AI agent that explains why a business number moved, and first checks whether the data broke.**

When orders or revenue suddenly drop, an analyst usually spends hours slicing dashboards, only to find out
half the time that a pipeline loaded partial data. Metric Detective does that triage automatically:

1. forecasts what every metric *should* have been, with a calibrated band of normal values;
2. flags days that leave the band;
3. runs data health checks to decide **data bug or real business change**;
4. for real changes, finds the **segment** that explains the gap;
5. writes a plain-English explanation in which **every number is checked against the evidence**, with the SQL to verify it.

It is tested on a bench of **200 planted incidents** with known answers, run on the real
[Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (98,015 orders, 2017–2018).

> **Live demo:** _link added after deployment_ · Try **Break the data**: plant an incident yourself and watch the agent find it.

| Incident found on real Olist data | Break the data: plant a problem, watch it get caught |
|---|---|
| ![Incidents](docs/incident.png) | ![Break the data](docs/break.png) |

---

## Results (Olist, 200 planted incidents, 6-month monitoring window Feb–Aug 2018)

| Measure | Result |
|---|---|
| Data bugs detected (late data, duplicate load, null burst, schema change, unit change) | **100%** (112 of 112) |
| Data bug vs real change called correctly, among detected incidents | **100%** |
| All incidents detected | 84.5% |
| Detected, counting data bugs and real changes that move the total by ≥10% | 98.7% |
| Planted segment named first / in top 3 (real segment changes that were detected) | 64.7% / 70.6% |
| Numbers in the explanation backed by evidence | 100% (template writer; the validator guards LLM text) |
| Median time per incident (detect + triage + root cause + explanation) | 0.45 s |
| Data checks failing on the untouched 182 days | 0 days |

By incident type:

| Type | Kind | Detected | Root cause in top 3 |
|---|---|---|---|
| Late or partial data | data bug | 100% | – |
| Duplicate load | data bug | 100% | – |
| Null burst | data bug | 100% | – |
| Schema change (column renamed) | data bug | 100% | – |
| Unit change (×100) | data bug | 100% | – |
| Segment drop (20–50% for 3–7 days) | real | 64% | 79% |
| Level shift (±8–15% from a date on) | real | 91% | – |
| Slow drift (−1.5% more each day, 14 days) | real | 91% | – |
| Mix shift (orders move to a cheaper category) | real | 14% | 33% |

### What I learned from the bench

**Watching segment *shares* instead of segment *counts* doubled the segment-drop detection rate.**
Olist's mid-2018 data has large company-wide swings: a national drop of about 45% in late May 2018 and very
low days in early July. Those widen every band. A segment's share of orders barely moves when the whole
country moves, so a drop in one state or payment type stands out against a tight band.

| Segment monitoring | Segment drops detected | Planted segment in top 3 (all real changes) | Alerts per segment series per month |
|---|---|---|---|
| Counts per segment | 27% | 44% | about 1.0 |
| **Shares per segment** | **64%** | **71%** | **about 0.8** |

**A root cause must move differently from the rest.** An early version named "credit card" as the cause of
a broad drop, because credit card is 75% of orders and so "explains" 86% of any drop. Now a segment is a
driver only if its own change differs clearly from everything else's; for a broad drop the agent says
no single segment explains it, which is the correct answer.

**Honest limits.**
* Mix shifts inside one small category move total revenue by only 1–3%, inside normal daily noise.
  Catching them needs revenue monitoring per category, the next thing I would add.
* Segment drops in small segments (4–9% of orders) move the total by 1–4% and are mostly missed.
* "Alerts on untouched data" (1.0–1.3 per series per month) is an upper bound on false alarms: some
  are real events in Olist, such as the late-May 2018 drop.
* Expected values in the bench come from forecasts made on clean data. Each forecast only uses data
  before its own week, so this is exact for incidents that start inside a week and slightly favourable
  for incidents spanning several weeks.

## How it works

```mermaid
flowchart LR
    A[Table: CSV or warehouse] --> B[Semantic layer<br/>metrics + breakdowns]
    B --> C[Daily series<br/>totals + segment shares]
    C --> D[Rolling backtest<br/>4 models, best per series]
    D --> E[Conformal bands<br/>80/90/95/99%]
    E --> F{Breach?}
    A --> G[Daily data checks<br/>7 checks]
    F -- yes --> H{Data bug or real?}
    G -- critical fail --> H
    H -- data --> I[Data incident<br/>which check, which day]
    H -- real --> J[Root cause<br/>explanatory power + surprise]
    I --> K[Explanation<br/>numbers validated + SQL]
    J --> K
```

| Step | Method |
|---|---|
| Semantic layer | Rules propose time column, key, measures and dimensions from a column profile; personal-data columns are excluded. Structured YAML, never raw SQL. |
| Forecast | Seasonal naive, AutoETS, AutoTheta and MSTL ([statsforecast](https://github.com/Nixtla/statsforecast)), refit every 7 days on history only. The model with the lowest error over the 8 weeks before the window wins. Theta and ETS beat seasonal naive (MASE 0.70–0.93). |
| Band of normal | Split conformal prediction on the chosen model's last 56 days of errors. Coverage is checked in the tests. |
| Breach rules | Single day beyond 99%; 2 of 3 days beyond 90% on one side; 3-day standardised sum; CUSUM for slow drifts. |
| Data checks | Completeness (day ends early), volume, null burst, duplicate keys, schema drift, unit change (×10/100/1000), unseen category value, mix shift (PSI). |
| Root cause | [Adtributor](https://www.usenix.org/conference/nsdi14/technical-sessions/presentation/bhagwan) (NSDI 2014): explanatory power and Jensen–Shannon surprise per segment, plus a "moved differently from the rest" test, then a beam search for two-dimension causes. Ratio metrics split into mix and rate effects. |
| Explanation | Deterministic template by default. With `ANTHROPIC_API_KEY` set, an LLM rewrites it from the evidence JSON; the text is rejected if any number in it is not in the evidence. |
| Ask | With a key: an LLM agent with five read-only tools. Without one: a guarded SQL console. All SQL is parsed with sqlglot: one SELECT, allow-listed table, LIMIT 1000, 10 s timeout. |

## Run it

```bash
git clone https://github.com/vineetverma31/metric-detective && cd metric-detective
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The repo ships with prebuilt workspaces in `data/`, so the app starts immediately. To rebuild from scratch:

```bash
# Olist: download the Kaggle zip and unzip it into data_raw/olist
python -m mdetect.cli build --dataset olist --src data_raw/olist
python -m mdetect.cli bench --dataset olist --n 200
# or the synthetic stand-in, no download needed
python -m mdetect.cli build --dataset sample
python -m pytest -q
```

Optional: put `ANTHROPIC_API_KEY` in `.streamlit/secrets.toml` to turn on the LLM explainer and the Ask agent.
`notebooks/foundation_models.py` compares TimesFM 2.5 and Chronos-Bolt with the classical models in Colab.

### Deploy free

1. Fork or push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo with main file `app/streamlit_app.py`.
3. Optional: add `ANTHROPIC_API_KEY` under the app's secrets and set a spending cap with your provider.

## Project layout

```
mdetect/            the engine (no Streamlit inside)
  semantic.py       column profile, proposed semantic layer, PII exclusion
  datasets.py       Olist loader, synthetic stand-in
  series.py         daily series and segment tables from the semantic layer
  forecast.py       rolling backtest, model selection, conformal bands
  detect.py         breach rules and incident grouping
  checks.py         7 data health checks and the data-vs-real verdict
  rca.py            root cause (Adtributor + beam search), mix vs rate effects
  explain.py        template writer, optional LLM, number validator
  sqlguard.py       read-only SQL guard
  agent.py          tool-using LLM agent for the Ask page
  inject.py         9 incident injectors with known answers
  bench.py          the 200-incident test bench
  pipeline.py       Workspace: build, scan, investigate, evidence SQL
app/                Streamlit app: Connect, Metric board, Incidents, Break the data, Ask, Test bench
tests/              unit tests (pytest), run in GitHub Actions
data/               prebuilt workspaces: olist (real, derived) and sample (synthetic)
```

## Data and licence

Code: MIT. `data/olist/` is derived from the Olist Brazilian E-Commerce Public Dataset (Kaggle, CC BY-NC-SA 4.0)
and keeps that licence. `data/sample/` is generated by `mdetect/datasets.py`.

Built by [Vineet Verma](https://github.com/vineetverma31).
