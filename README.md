# Financial News Signal Research

A daily time-series and cross-sectional factor research pipeline. It scores FNSPID financial-news headlines with a chronological logistic sentiment classifier, aligns each ticker-day signal to the next available trading session, reports information-coefficient statistics, and simulates long-only and dollar-neutral portfolios.

## Method

1. **Sentiment model** — Fit logistic regression on hashed unigram and bigram counts from the hand-labeled headlines dated before 2020. Evaluate classification ROC-AUC and accuracy on the separate January 2020 labels. No TF-IDF is used. Remove exact normalized January 2020 holdout headline matches from the FNSPID signal input.
2. **News features** — Apply the frozen logistic model to FNSPID headlines. Aggregate the decision-function score by ticker and New York calendar date.
3. **Temporal alignment** — Map each ticker-day feature to the next available trading session, then calculate adjusted open-to-close return for that session. This conservative one-session delay avoids using same-day price moves when exact news availability may be uncertain.
4. **Chronological evaluation** — Score 2020–2023 with the fixed pre-2020 classifier and fixed signal rule; report year-by-year outcomes. The forward-return target is derived separately from prices and written to its own holdout label file; it never enters the news feature.
5. **Quant statistics** — Report daily Pearson IC, Spearman rank IC, annualized rank IC information ratio, Newey–West t-statistic for mean rank IC, positive-IC session share, and directional hit rate. Require at least five tickers with signals per session.

The pipeline reports a long-only portfolio investing equally in the top signal quintile and holding no residual cash, alongside a dollar-neutral top/bottom quintile portfolio. The zero-return cash benchmark is appropriate for the dollar-neutral book. Costs are modeled at 10 bps per traded dollar; turnover is based on changes between target weights and is approximate.

## Data setup

FNSPID reports 15.7 million news records and 29.7 million daily price records across 4,775 companies, covering 1999–2023. The original repo links a 23.2 GB Nasdaq CSV. To avoid downloading that row-oriented file, `prepare_fnspid_subset.py` streams a Parquet mirror of the FNSPID Nasdaq subset and asks the Parquet reader for only `Date`, `Article_title`, and `Stock_symbol`, filtered to 2004–2023. It keeps all rows with a valid date, title, and ticker. The completed subset has **5,744,601 rows**, dated **2009-02-14 through 2023-12-31**, as recorded in the manifest. This mirror therefore does not supply the requested 2004–2008 history, although it does provide multiple post-training years for the time-series holdout. [FNSPID paper](https://arxiv.org/abs/2402.06698) · [FNSPID paper repo](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) · [FNSPID Parquet mirror](https://huggingface.co/datasets/sabareesh88/FNSPID_nasdaq) · [Hugging Face Parquet streaming and column selection](https://huggingface.co/docs/datasets/v4.8.1/stream)

The resulting local layout is:

```
Data/FNSPID/
├── Stock_news/fnspid_2004_2023_sample.csv.gz
├── Stock_news/fnspid_2004_2023_manifest.json
└── Stock_price/full_history.zip
```

The price archive is about 590 MB; it is already present at the path above. Downloaded FNSPID data and generated results are excluded from Git.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 prepare_fnspid_subset.py
python3 Sentiment_Analysis_Based_Strategy.py
```

Optional paths and dates:

```bash
python3 Sentiment_Analysis_Based_Strategy.py \
  --news Data/FNSPID/Stock_news/fnspid_2004_2023_sample.csv.gz \
  --prices Data/FNSPID/Stock_price/full_history.zip \
  --start 2020-01-01 --test-start 2020-01-01 --end 2023-12-31
```

Outputs are written under `Data/FNSPID/`:

- `ticker_day_logistic_features.csv` — aggregated sentiment and headline counts.
- `classifier_metrics.csv` — Labeled-headline classification metrics.
- `quant_metrics.csv` — four-year retrospective and year-by-year factor statistics.
- `forward_return_labels_holdout.csv` — separate 2020–2023 ticker/date/forward-return labels, kept out of feature generation.
- `portfolio_metrics.csv` — gross and net CAGR, total return, Sharpe, volatility, drawdown, turnover, and cost assumption.
- `portfolio_daily_returns.csv` — daily gross/net dollar-neutral portfolio returns, costs, turnover, and equity series.
- `long_only_portfolio_metrics.csv` and `long_only_portfolio_daily_returns.csv` — long-only gross/net performance and daily series.
- `Stock_news/fnspid_2004_2023_manifest.json` — source revision, requested fields, date coverage, and exact retained record count.

The logistic classifier is trained locally from `Data/LabelledNewsData.csv`.

## Data and interpretation limits

- FNSPID's released price history and headline coverage are daily research data, not a point-in-time exchange feed. The script therefore delays signal use until the next trading session and does not make intraday claims.
- A date-only news row is interpreted as known by that date and mapped to a later session. Timestamped records are converted from UTC to the New York market date.
- Rank IC and ICIR are noisy in small cross-sections; the number of names and evaluated sessions should accompany any reported figure. Statistical significance is estimated with a Newey–West correction using five lags.
- Historical security membership, ticker changes, and corporate-action adjustments may create survivorship or data-quality effects. Inspect coverage and price joins before interpreting results.
- The FNSPID repository's latest README says rights for commercial and research use were released, while its disclaimer still restricts commercial use. Confirm the applicable terms before public redistribution or commercial use. [FNSPID repository terms](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)

## Current results (January 2020 classifier holdout; 2020–2023 retrospective signal evaluation)

### Classifier holdout

The classifier was trained on headlines dated 2017-11-10 through 2019-12-31 and evaluated on a separate January 2020 label split.

| Measure | Result |
|---|---:|
| Training headlines | 8,523 |
| Holdout headlines | 947 |
| ROC-AUC | 0.9903 |
| Accuracy | 96.09% |
| Majority-class accuracy baseline | 50.37% |

The classification scores are unusually high. The labeled corpus may contain duplicates or source/style artifacts; validate on an independent, deduplicated set before making generalization claims.

### Signal evaluation

| Measure | 2020–2023 retrospective evaluation |
|---|---:|
| Sessions | 998 |
| Ticker-days | 607,718 |
| Mean daily rank IC | 0.0264 |
| Annualized rank IC IR | 6.65 |
| Newey–West rank-IC t-statistic | 12.85 |
| Sessions with positive rank IC | 69.34% |

| Year | Mean daily rank IC |
|---|---:|
| 2020 | 0.0329 |
| 2021 | 0.0233 |
| 2022 | 0.0286 |
| 2023 | 0.0204 |

### Portfolio simulations

Both portfolios use the same daily sentiment signal and next-session adjusted open-to-close returns. Estimated costs are 10 bps per traded dollar; the benchmark is cash at 0%.

| Strategy | Gross total return | Gross CAGR | Gross Sharpe | Net total return | Net CAGR | Net Sharpe | Avg. one-way daily turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long-only top quintile | 82.35% | 16.38% | 0.92 | −69.63% | −25.99% | −1.54 | 89.77% |
| Dollar-neutral top/bottom quintiles | 99.79% | 19.10% | 3.13 | −67.01% | −24.42% | −4.94 | 90.21% |

The 2020–2023 evaluation is retrospective: 2020–2021 were previously development years, and 2022–2023 results have already been reviewed. It is not a pristine untouched test. Portfolio estimates are provisional because execution, short borrow, overnight exposure, and turnover are simplified. High turnover makes net performance sensitive to costs; do not present gross results as validated trading performance. Re-run the pipeline after data or code changes.
