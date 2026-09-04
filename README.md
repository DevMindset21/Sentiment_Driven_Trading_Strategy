# Sentiment-Driven Cross-Sectional Equity Strategy

A news-sentiment trading strategy that blends a machine-learned sentiment classifier with a finance-specific sentiment lexicon to build daily long/short equity signals, backtested cross-sectionally against an equal-weight benchmark.

## How it works

1. **Sentiment model** — A TF-IDF + Logistic Regression classifier is trained on hand-labeled financial headlines (`Data/LabelledNewsData.csv`) to predict positive/negative sentiment.
2. **Lexicon sentiment** — VADER's sentiment lexicon is extended with a finance-specific word list (`Data/LexiconData.csv`, scaled affinity/negativity scores) to score headlines on domain vocabulary VADER wouldn't otherwise capture.
3. **Blended signal** — Per-headline sentiment = `0.6 * model_score + 0.4 * lexicon_score`, aggregated to a daily per-ticker sentiment score, then combined with a rolling z-scored news-intensity measure (`0.7 * sentiment_z + 0.3 * news_intensity_z`).
4. **Portfolio construction** — Each day, tickers are ranked by signal; the top quintile is held long and the bottom quintile short (equal-weighted within each side, dollar-neutral), rebalanced daily against next-day forward returns to avoid lookahead bias.
5. **Costs & evaluation** — Positions are charged 10 bps per unit of turnover. Performance is evaluated against an equal-weight benchmark using Sharpe/Sortino, drawdown, turnover, and daily Information Coefficient (Spearman rank correlation of signal vs. forward return).

## Results (latest run)

**Sentiment classifier** (held-out test set): ROC-AUC 0.988, 95% accuracy.

**Strategy performance (net of trading costs):**

| Metric | Strategy (net) | Benchmark |
|---|---|---|
| Annualized return | 52.75% | 112.98% |
| Annualized volatility | 45.37% | 78.06% |
| Sharpe ratio | 1.16 | 1.45 |
| Sortino ratio | 1.83 | — |
| Max drawdown | -55.41% | -77.28% |
| CAGR | 52.96% | 128.75% |
| Total return | 766.10% | 6588.54% |
| Avg. daily turnover | 19.84% | — |

Mean daily IC: 0.023 (t-stat 0.63) — the signal has weak, not statistically significant, standalone predictive power over this sample; the long/short construction meaningfully reduces drawdown and volatility relative to the benchmark, at the cost of upside capture.

*Numbers depend on the underlying data window; re-run the script to regenerate them.*

## Project structure

```
.
├── Sentiment_Analysis_Based_Strategy.py   # Main strategy script (also available as a notebook)
├── requirements.txt
└── Data/
    ├── LabelledNewsData.csv               # Hand-labeled headlines (sentiment: 0/1)
    ├── LexiconData.csv                    # Finance-specific sentiment lexicon
    ├── Step2.2_ReturnData.csv             # Price/return data
    ├── Step3_NewsAndReturnData.csv        # Headlines joined with returns and prices
    ├── Step4_DataWithSentimentsResults.csv
    └── Raw Headline Data/                 # Daily raw headline JSON files
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -c "import nltk; nltk.download('vader_lexicon')"
```

## Running

```bash
python3 Sentiment_Analysis_Based_Strategy.py
```

The script trains the sentiment model, builds the daily signal, runs the backtest, and prints a performance summary to stdout. It also generates diagnostic plots (sentiment distribution, signal vs. forward return, IC over time, turnover, rolling Sharpe, equity curve, drawdown) via `matplotlib`/`seaborn`. When run in a non-interactive/headless environment, set `MPLBACKEND=Agg` to avoid blocking on `plt.show()`:

```bash
MPLBACKEND=Agg python3 Sentiment_Analysis_Based_Strategy.py
```

## Methodology notes

- **No lookahead**: signals are built from same-day data and evaluated against *next*-day forward returns.
- **Outlier handling**: forward returns are winsorized at the 1st/99th percentiles before portfolio construction.
- **Dollar-neutral**: long and short legs are each weighted to 50% gross exposure, so the portfolio is market-neutral by construction.
- **Costs**: 10 bps per unit of one-way turnover is deducted daily.

## Disclaimer

This project is for research and educational purposes only. It is not investment advice, and past backtested performance is not indicative of future results.
