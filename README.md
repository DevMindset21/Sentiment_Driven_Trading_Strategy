# Financial News Signal Research

A daily time-series and cross-sectional factor research pipeline. It scores FNSPID financial-news headlines with a chronological logistic sentiment classifier, aligns each ticker-day signal to the next available trading session, reports information-coefficient statistics and simulates a daily dollar-neutral long/short portfolio.

## Research question

Does logistic headline sentiment contain information about the next US trading session's adjusted open-to-close return?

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
- `classifier_metrics.csv` — chronological labeled-headline classification metrics.
- `quant_metrics.csv` — four-year retrospective and year-by-year factor statistics.
- `forward_return_labels_holdout.csv` — separate 2020–2023 ticker/date/forward-return labels, kept out of feature generation.
- `portfolio_metrics.csv` — gross and net CAGR, total return, Sharpe, volatility, drawdown, turnover, and cost assumption.
- `portfolio_daily_returns.csv` — daily gross/net dollar-neutral portfolio returns, costs, turnover, and equity series.
- `long_only_portfolio_metrics.csv` and `long_only_portfolio_daily_returns.csv` — long-only gross/net performance and daily series.
- `Stock_news/fnspid_2004_2023_manifest.json` — source revision, requested fields, date coverage, and exact retained record count.

The logistic classifier is trained locally from `Data/LabelledNewsData.csv`; no pretrained model download is required. Runtime depends mainly on the number of 2020–2023 news records.

## Data and interpretation limits

- FNSPID's released price history and headline coverage are daily research data, not a point-in-time exchange feed. The script therefore delays signal use until the next trading session and does not make intraday claims.
- A date-only news row is interpreted as known by that date and mapped to a later session. Timestamped records are converted from UTC to the New York market date.
- Rank IC and ICIR are noisy in small cross-sections; the number of names and evaluated sessions should accompany any reported figure. Statistical significance is estimated with a Newey–West correction using five lags.
- Historical security membership, ticker changes, and corporate-action adjustments may create survivorship or data-quality effects. Inspect coverage and price joins before interpreting results.
- The FNSPID repository's latest README says rights for commercial and research use were released, while its disclaimer still restricts commercial use. Confirm the applicable terms before public redistribution or commercial use. [FNSPID repository terms](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)

## Current results (January 2020 classifier holdout; 2020–2023 retrospective signal evaluation)

The classifier was trained on 8,523 labeled headlines dated 2017-11-10 through 2019-12-31 and evaluated on 947 labels dated 2020-01-01 through 2020-01-18. ROC-AUC was **0.9903**, accuracy **0.9609**, versus a majority-class baseline of **0.5037**. Treat these high figures cautiously: the labeled corpus may contain duplicates or source/style artifacts, so validate on a deduplicated independent set before making generalization claims.

The signal evaluation covers 998 sessions from 2020–2023 and 607,718 ticker-days. Mean daily rank IC was **0.0264**, annualized rank IC IR **6.65**, Newey–West rank-IC t-statistic **12.85**, and positive rank IC share **69.34%**. Annual mean rank ICs were 0.0329 (2020), 0.0233 (2021), 0.0286 (2022), and 0.0204 (2023).

The long-only portfolio invests equally in the top signal quintile, with the remaining capital in cash. Across 998 sessions, gross total return was **82.35%**, CAGR **16.38%**, and Sharpe **0.92**. At 10 bps per traded dollar, estimated net total return was **−69.63%**, CAGR **−25.99%**, and Sharpe **−1.54**; average one-way daily turnover was **89.77%**.

The dollar-neutral portfolio uses fixed equal-weight top/bottom signal quintiles, 50% long and 50% short. Across 998 sessions, gross total return was **99.79%**, CAGR **19.10%**, and Sharpe **3.13**. At 10 bps per traded dollar, estimated net total return was **−67.01%**, CAGR **−24.42%**, and Sharpe **−4.94**. Average one-way daily turnover was **90.21% of NAV**; estimated cost is about 18.04 bps of NAV per average session. The zero-return cash benchmark returned **0%**.

The 2020–2023 extension is a retrospective stability check: 2020–2021 were previously designated development years, and 2022–2023 results have already been reviewed. It is not a pristine untouched four-year test. The Sharpe and return estimates remain provisional because costs, fills, short borrow, overnight exposure, and turnover are simplified. Do not present them as validated trading performance. The classifier scores are unusually high and also need an independent, deduplicated labeled set. Re-run the pipeline after data or code changes.
