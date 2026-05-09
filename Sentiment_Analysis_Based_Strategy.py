from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score

# # 6. NLP-Driven Strategy
# This section replaces the earlier heuristic with a leakage-aware pipeline:
# - train a TF-IDF + Logistic Regression sentiment model on labeled headlines
# - blend ML sentiment with a finance lexicon sentiment score
# - create cross-sectional long/short positions using sentiment shock and news intensity
# - evaluate against an equal-weight benchmark

# ## 6.1 Load data and train a compact sentiment model
DATA_DIR = Path("Data")
news_df = pd.read_csv(DATA_DIR / "Step3_NewsAndReturnData.csv", sep="|").dropna()
news_df["date"] = pd.to_datetime(news_df["date"])

labels_df = pd.read_csv(DATA_DIR / "LabelledNewsData.csv", encoding="ISO-8859-1")
labels_df = labels_df.dropna(subset=["headline", "sentiment"]).copy()
labels_df["sentiment"] = labels_df["sentiment"].astype(int)

news_df.head()


# ## 6.2 Financial lexicon sentiment (VADER + stock lexicon)
lex_df = pd.read_csv(DATA_DIR / "LexiconData.csv")
lex_df["sentiment"] = (lex_df["Aff_Score"] + lex_df["Neg_Score"]) / 2
lex_df = lex_df[lex_df["Item"].str.contains(" ") == False]

stock_lex = dict(zip(lex_df["Item"], lex_df["sentiment"]))
max_pos = max(stock_lex.values())
min_neg = min(stock_lex.values())
scaled_lex = {}
for word, score in stock_lex.items():
    if score > 0:
        scaled_lex[word] = score / max_pos * 4
    elif score < 0:
        scaled_lex[word] = score / min_neg * -4
    else:
        scaled_lex[word] = 0

sia = SentimentIntensityAnalyzer()
sia.lexicon.update(scaled_lex)

news_df["sentiment_lex"] = news_df["headline"].apply(lambda s: sia.polarity_scores(s)["compound"])
news_df[["headline", "sentiment_lex"]].head()


# ## 6.3 Train a TF-IDF + Logistic Regression sentiment model

X_train, X_test, y_train, y_test = train_test_split(
    labels_df["headline"],
    labels_df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=labels_df["sentiment"],
)

sentiment_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

sentiment_model.fit(X_train, y_train)

y_pred = sentiment_model.predict(X_test)
y_prob = sentiment_model.predict_proba(X_test)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print(classification_report(y_test, y_pred))


# ## 6.4 Blend model + lexicon sentiment and build daily signals
news_df["sentiment_ml"] = sentiment_model.predict_proba(news_df["headline"])[:, 1]
news_df["sentiment_ml"] = (news_df["sentiment_ml"] - 0.5) * 2

news_df["sentiment_blend"] = 0.6 * news_df["sentiment_ml"] + 0.4 * news_df["sentiment_lex"]

# Aggregate to daily ticker-level signals
signal_df = (
    news_df.groupby(["ticker", "date"], as_index=False)
    .agg(
        daily_sentiment=("sentiment_blend", "mean"),
        sentiment_std=("sentiment_blend", "std"),
        news_count=("headline", "count"),
        close=("Close", "last"),
        event_ret=("eventRet", "mean"),
    )
)

signal_df["sentiment_z"] = signal_df.groupby("ticker")["daily_sentiment"].transform(
    lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std()
)

signal_df["news_intensity_z"] = signal_df.groupby("ticker")["news_count"].transform(
    lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std()
)

signal_df[["sentiment_z", "news_intensity_z"]] = signal_df[["sentiment_z", "news_intensity_z"]].fillna(0)

signal_df["signal"] = 0.7 * signal_df["sentiment_z"] + 0.3 * signal_df["news_intensity_z"]

# Forward returns (next trading day) to avoid lookahead
signal_df["forward_ret"] = signal_df.groupby("ticker")["event_ret"].shift(-1)

signal_df.head()


# ## 6.5 Insightful plots (sentiment diagnostics)
plot_df = signal_df.dropna(subset=["forward_ret"]).copy()
plot_df = plot_df[plot_df["forward_ret"].abs() < plot_df["forward_ret"].quantile(0.995)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(plot_df["daily_sentiment"], bins=40, kde=True, ax=axes[0])
axes[0].set_title("Daily blended sentiment distribution")
axes[0].set_xlabel("Blended sentiment")

sns.regplot(
    data=plot_df,
    x="signal",
    y="forward_ret",
    scatter_kws={"alpha": 0.4, "s": 20},
    line_kws={"color": "black"},
    ax=axes[1],
)
axes[1].set_title("Signal vs next-day return")
axes[1].set_xlabel("Signal")
axes[1].set_ylabel("Forward return")

plt.tight_layout()
plt.show()

plot_df["signal_bucket"] = pd.qcut(plot_df["signal"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])

bucket_ret = (
    plot_df.groupby("signal_bucket", observed=True)["forward_ret"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(8, 4))
sns.barplot(data=bucket_ret, x="signal_bucket", y="forward_ret")
plt.title("Average forward return by signal quintile")
plt.xlabel("Signal quintile")
plt.ylabel("Mean forward return")
plt.show()


# ## 6.6 Cross-sectional long/short portfolio (top/bottom quintile)
strategy_df = signal_df.dropna(subset=["forward_ret"]).copy()

# Winsorize forward returns to reduce outlier impact
lower, upper = strategy_df["forward_ret"].quantile([0.01, 0.99])
strategy_df["forward_ret"] = strategy_df["forward_ret"].clip(lower, upper)

strategy_df["rank"] = strategy_df.groupby("date")["signal"].rank(pct=True)
strategy_df["position"] = 0
strategy_df.loc[strategy_df["rank"] >= 0.8, "position"] = 1
strategy_df.loc[strategy_df["rank"] <= 0.2, "position"] = -1


def _weight(group: pd.DataFrame) -> pd.Series:
    longs = group["position"] == 1
    shorts = group["position"] == -1
    n_long = longs.sum()
    n_short = shorts.sum()
    weights = np.zeros(len(group))
    if n_long > 0:
        weights[longs.values] = 0.5 / n_long
    if n_short > 0:
        weights[shorts.values] = -0.5 / n_short
    return pd.Series(weights, index=group.index)


strategy_df["weight"] = strategy_df.groupby("date", group_keys=False).apply(_weight)

strategy_df = strategy_df.sort_values(["ticker", "date"])
strategy_df["prev_weight"] = strategy_df.groupby("ticker")["weight"].shift(1).fillna(0)
strategy_df["turnover"] = (strategy_df["weight"] - strategy_df["prev_weight"]).abs()
strategy_df["weighted_ret"] = strategy_df["weight"] * strategy_df["forward_ret"]

daily_gross = strategy_df.groupby("date")["weighted_ret"].sum()
daily_turnover = strategy_df.groupby("date")["turnover"].sum() / 2

cost_bps = 10
trading_cost = daily_turnover * cost_bps / 10000

daily_net = daily_gross - trading_cost
benchmark = strategy_df.groupby("date")["forward_ret"].mean()

performance_df = pd.DataFrame({
    "strategy_gross": daily_gross,
    "strategy_net": daily_net,
    "benchmark": benchmark,
    "turnover": daily_turnover,
}).dropna()

performance_df.head()


# ## 6.7 Strategy performance summary
def performance_stats(returns: pd.Series, freq: int = 252) -> pd.Series:
    returns = returns.dropna()
    mean_ret = returns.mean() * freq
    vol = returns.std(ddof=0) * np.sqrt(freq)
    sharpe = mean_ret / vol if vol != 0 else np.nan
    downside = returns[returns < 0].std(ddof=0) * np.sqrt(freq)
    sortino = mean_ret / downside if downside != 0 else np.nan
    cum = (1 + returns).cumprod()
    drawdown = cum / cum.cummax() - 1
    max_dd = drawdown.min()
    win_rate = (returns > 0).mean()
    return pd.Series({
        "ann_return": mean_ret,
        "ann_vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
    })

stats = pd.DataFrame({
    "strategy_gross": performance_stats(performance_df["strategy_gross"]),
    "strategy_net": performance_stats(performance_df["strategy_net"]),
    "benchmark": performance_stats(performance_df["benchmark"]),
})

stats


# ## 6.8 Robustness diagnostics (IC, turnover, rolling metrics)
ic_series = strategy_df.groupby("date").apply(
    lambda df: df["signal"].corr(df["forward_ret"], method="spearman")
)

rolling_sharpe = (
    performance_df["strategy_net"].rolling(60).mean()
    / performance_df["strategy_net"].rolling(60).std()
) * np.sqrt(252)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0, 0].plot(performance_df.index, (1 + performance_df["strategy_net"]).cumprod(), label="Strategy")
axes[0, 0].plot(performance_df.index, (1 + performance_df["benchmark"]).cumprod(), label="Benchmark")
axes[0, 0].set_title("Cumulative returns")
axes[0, 0].legend()

axes[0, 1].plot(ic_series.index, ic_series, color="tab:purple")
axes[0, 1].axhline(ic_series.mean(), color="black", linestyle="--", linewidth=1)
axes[0, 1].set_title("Daily IC (Spearman)")
axes[0, 1].set_ylabel("IC")

axes[1, 0].plot(performance_df.index, performance_df["turnover"], color="tab:orange")
axes[1, 0].set_title("Daily turnover")
axes[1, 0].set_ylabel("Turnover")

axes[1, 1].plot(rolling_sharpe.index, rolling_sharpe, color="tab:green")
axes[1, 1].axhline(0, color="black", linewidth=1)
axes[1, 1].set_title("Rolling 60D Sharpe (net)")
axes[1, 1].set_ylabel("Sharpe")

plt.tight_layout()
plt.show()

print("Average IC:", ic_series.mean())
print("IC t-stat:", ic_series.mean() / (ic_series.std(ddof=0) / np.sqrt(ic_series.dropna().shape[0])))


# ## 6.9 Backtest report (equity curve, drawdowns, yearly returns)
initial_capital = 100000

bt_df = performance_df.copy()
bt_df = bt_df.sort_index()

bt_df["equity_net"] = initial_capital * (1 + bt_df["strategy_net"]).cumprod()
bt_df["equity_gross"] = initial_capital * (1 + bt_df["strategy_gross"]).cumprod()
bt_df["equity_benchmark"] = initial_capital * (1 + bt_df["benchmark"]).cumprod()

rolling_max = bt_df["equity_net"].cummax()

bt_df["drawdown"] = bt_df["equity_net"] / rolling_max - 1

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

axes[0].plot(bt_df.index, bt_df["equity_net"], label="Strategy (net)")
axes[0].plot(bt_df.index, bt_df["equity_gross"], label="Strategy (gross)", alpha=0.6)
axes[0].plot(bt_df.index, bt_df["equity_benchmark"], label="Benchmark", alpha=0.8)
axes[0].set_title("Equity curve")
axes[0].set_ylabel("Portfolio value")
axes[0].legend()

axes[1].fill_between(bt_df.index, bt_df["drawdown"], 0, color="tab:red", alpha=0.3)
axes[1].set_title("Drawdown (net)")
axes[1].set_ylabel("Drawdown")
axes[1].set_xlabel("Date")

plt.tight_layout()
plt.show()

annual_returns = bt_df["strategy_net"].resample("YE").apply(lambda x: (1 + x).prod() - 1)
benchmark_annual = bt_df["benchmark"].resample("YE").apply(lambda x: (1 + x).prod() - 1)

annual_df = pd.DataFrame({
    "strategy_net": annual_returns,
    "benchmark": benchmark_annual,
})

annual_df.index = annual_df.index.year
annual_df


# ## 6.10 Resume-ready performance summary
def _format_pct(value: float) -> str:
    if value is None or np.isnan(value):
        return "n/a"
    return f"{value * 100:.2f}%"


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0 or np.isnan(denominator):
        return np.nan
    return numerator / denominator


net_stats = stats["strategy_net"]
benchmark_stats = stats["benchmark"]

total_return = bt_df["equity_net"].iloc[-1] / initial_capital - 1
benchmark_total_return = bt_df["equity_benchmark"].iloc[-1] / initial_capital - 1
trading_days = performance_df.shape[0]
cagr = (1 + total_return) ** _safe_ratio(252, trading_days) - 1 if trading_days else np.nan
benchmark_cagr = (1 + benchmark_total_return) ** _safe_ratio(252, trading_days) - 1 if trading_days else np.nan

ic_mean = ic_series.mean()
ic_tstat = _safe_ratio(
    ic_mean,
    ic_series.std(ddof=0) / np.sqrt(ic_series.dropna().shape[0])
)

avg_turnover = performance_df["turnover"].mean()

print("\n=== Resume-Ready Performance Snapshot (Net) ===")
print(f"Annualized return: {_format_pct(net_stats['ann_return'])}")
print(f"Annualized volatility: {_format_pct(net_stats['ann_vol'])}")
print(f"Sharpe ratio: {net_stats['sharpe']:.2f}")
print(f"Sortino ratio: {net_stats['sortino']:.2f}")
print(f"Max drawdown: {_format_pct(net_stats['max_drawdown'])}")
print(f"Win rate (daily): {_format_pct(net_stats['win_rate'])}")
print(f"Total return: {_format_pct(total_return)}")
print(f"CAGR: {_format_pct(cagr)}")
print(f"Average daily turnover: {_format_pct(avg_turnover)}")
print(f"Information Coefficient (mean): {ic_mean:.3f}")
print(f"IC t-stat: {ic_tstat:.2f}")

print("\n=== Benchmark Snapshot ===")
print(f"Annualized return: {_format_pct(benchmark_stats['ann_return'])}")
print(f"Annualized volatility: {_format_pct(benchmark_stats['ann_vol'])}")
print(f"Sharpe ratio: {benchmark_stats['sharpe']:.2f}")
print(f"Max drawdown: {_format_pct(benchmark_stats['max_drawdown'])}")
print(f"Total return: {_format_pct(benchmark_total_return)}")
print(f"CAGR: {_format_pct(benchmark_cagr)}")

