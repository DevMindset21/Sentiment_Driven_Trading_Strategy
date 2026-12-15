from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score


DATA_DIR = Path("Data/FNSPID")
NEWS_PATH = DATA_DIR / "Stock_news/fnspid_2004_2023_sample.csv.gz"
PRICE_ZIP_PATH = DATA_DIR / "Stock_price/full_history.zip"
FEATURE_PATH = DATA_DIR / "ticker_day_logistic_features.csv"
METRICS_PATH = DATA_DIR / "quant_metrics.csv"
LABELS_PATH = DATA_DIR / "forward_return_labels_holdout.csv"
LABELS_DATA_PATH = Path("Data/LabelledNewsData.csv")
START_DATE = pd.Timestamp("2020-01-01")
TEST_START = pd.Timestamp("2020-01-01")
END_DATE = pd.Timestamp("2023-12-31")
INFERENCE_BATCH_SIZE = 128
NEWS_CHUNK_SIZE = 100_000
LABEL_TEST_START = pd.Timestamp("2020-01-01")
MIN_CROSS_SECTION = 5
NEWEY_WEST_LAGS = 5
PORTFOLIO_COST_BPS = 10.0


def normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def find_column(columns: list[str], aliases: tuple[str, ...]) -> str:
    by_normalized = {normalized_name(column): column for column in columns}
    for alias in aliases:
        if normalized_name(alias) in by_normalized:
            return by_normalized[normalized_name(alias)]
    raise ValueError(f"Could not find any of {aliases} in columns: {columns}")


def market_dates(values: pd.Series) -> pd.Series:
    """Convert timestamped news to New York dates, preserving date-only records."""
    raw = values.astype(str).str.strip()
    parsed = pd.to_datetime(raw, errors="coerce", utc=True)
    dates = parsed.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    date_only = raw.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    if date_only.any():
        dates.loc[date_only] = pd.to_datetime(raw.loc[date_only], errors="coerce").dt.normalize()
    return dates


def train_logistic_classifier(labels_path: Path) -> tuple[HashingVectorizer, LogisticRegression, set[str], dict[str, float | int | str]]:
    """Train through 2019 and report classification only on January 2020 labels."""
    labels = pd.read_csv(labels_path, encoding="latin-1")
    required = {"datetime", "headline", "sentiment"}
    if not required.issubset(labels.columns):
        raise ValueError(f"Label data must contain {sorted(required)}")
    labels["date"] = pd.to_datetime(labels["datetime"], errors="coerce")
    labels["headline"] = labels["headline"].fillna("").astype(str).str.strip()
    labels["sentiment"] = pd.to_numeric(labels["sentiment"], errors="coerce")
    labels = labels.dropna(subset=["date", "sentiment"])
    labels = labels[labels["sentiment"].isin([0, 1]) & labels["headline"].ne("")]
    train = labels[labels["date"] < LABEL_TEST_START]
    test = labels[labels["date"].between(LABEL_TEST_START, pd.Timestamp("2020-01-31 23:59:59"))]
    if train.empty or test.empty or train["sentiment"].nunique() < 2:
        raise ValueError("Need both classes in pre-2020 training labels and Jan 2020 holdout labels")
    vectorizer = HashingVectorizer(
        n_features=2**18, alternate_sign=False, norm="l2", ngram_range=(1, 2),
        lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b",
    )
    classifier = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000,
                                    solver="liblinear", random_state=17)
    classifier.fit(vectorizer.transform(train["headline"]), train["sentiment"].astype(int))
    probabilities = classifier.predict_proba(vectorizer.transform(test["headline"]))[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    test_y = test["sentiment"].astype(int)
    norm = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())
    excluded = {norm(text) for text in test["headline"]}
    report: dict[str, float | int | str] = {
        "train_rows": int(len(train)), "train_start": str(train["date"].min().date()),
        "train_end": str(train["date"].max().date()), "test_rows": int(len(test)),
        "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date()),
        "roc_auc": float(roc_auc_score(test_y, probabilities)),
        "accuracy": float(accuracy_score(test_y, predictions)),
        "majority_baseline_accuracy": float(test_y.value_counts(normalize=True).max()),
    }
    return vectorizer, classifier, excluded, report


def news_column_map(path: Path) -> dict[str, str]:
    columns = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
    return {
        "date": find_column(columns, ("Date", "published_at", "datetime", "timestamp")),
        "ticker": find_column(columns, ("Stock_symbol", "Stock_symbol ", "ticker", "symbol")),
        "text": find_column(columns, ("Article_title", "headline", "title", "Text")),
    }


def score_news_to_daily_features(path: Path, start: pd.Timestamp, end: pd.Timestamp,
                                 vectorizer: HashingVectorizer, classifier: LogisticRegression,
                                 excluded_headlines: set[str]) -> pd.DataFrame:
    """Stream FNSPID news and retain only daily aggregates, never raw article text."""
    columns = news_column_map(path)
    usecols = list(dict.fromkeys(columns.values()))
    totals: dict[tuple[str, pd.Timestamp], list[float]] = {}
    min_date: pd.Timestamp | None = None
    max_date: pd.Timestamp | None = None
    rows_seen = 0

    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        chunksize=NEWS_CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False,
    ):
        chunk = chunk.rename(
            columns={value: key for key, value in columns.items()}
        )
        chunk["ticker"] = chunk["ticker"].astype(str).str.upper().str.strip()
        chunk["text"] = chunk["text"].fillna("").astype(str).str.strip()
        chunk["headline_key"] = chunk["text"].map(normalized_name)
        # FNSPID's processed news timestamps are UTC; date-only rows retain their date.
        chunk["date"] = market_dates(chunk["date"])
        chunk = chunk.dropna(subset=["date"])
        chunk = chunk[
            chunk["date"].between(start, end)
            & chunk["ticker"].ne("")
            & chunk["text"].ne("")
            & ~chunk["headline_key"].isin(excluded_headlines)
        ].copy()
        if chunk.empty:
            continue

        chunk["sentiment"] = classifier.decision_function(vectorizer.transform(chunk["text"]))
        grouped = chunk.groupby(["ticker", "date"], sort=False)["sentiment"].agg(["sum", "count"])
        for (ticker, date), row in grouped.iterrows():
            key = (str(ticker), pd.Timestamp(date))
            state = totals.setdefault(key, [0.0, 0.0])
            state[0] += float(row["sum"])
            state[1] += float(row["count"])
        chunk_min, chunk_max = chunk["date"].min(), chunk["date"].max()
        min_date = chunk_min if min_date is None else min(min_date, chunk_min)
        max_date = chunk_max if max_date is None else max(max_date, chunk_max)
        rows_seen += len(chunk)
        if rows_seen and rows_seen % 250_000 < len(chunk):
            print(f"Scored {rows_seen:,} in-window headlines", flush=True)

    if not totals:
        raise ValueError(f"No usable FNSPID headlines found between {start.date()} and {end.date()}")

    features = pd.DataFrame(
        [
            (ticker, date, value[0] / value[1], int(value[1]))
            for (ticker, date), value in totals.items()
        ],
        columns=["ticker", "date", "signal", "news_count"],
    ).sort_values(["ticker", "date"])
    features["model"] = "logistic_hashing_1_2gram"
    print(f"News rows scored: {rows_seen:,}")
    print(f"Headline date range: {min_date.date()} to {max_date.date()}") # type: ignore
    return features


def price_column_map(frame: pd.DataFrame) -> dict[str, str]:
    columns = list(frame.columns)
    result = {
        "date": find_column(columns, ("Date", "datetime", "timestamp")),
        "open": find_column(columns, ("Open", "open")),
        "close": find_column(columns, ("Close", "close")),
    }
    try:
        result["adj_close"] = find_column(columns, ("Adj Close", "Adj_Close", "Adjusted Close"))
    except ValueError:
        result["adj_close"] = result["close"]
    return result


def load_prices(price_zip: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Load ticker CSVs from the official FNSPID price archive."""
    pieces: list[pd.DataFrame] = []
    with zipfile.ZipFile(price_zip) as archive:
        members = [
            name for name in archive.namelist()
            if name.lower().endswith((".csv", ".parquet", ".pq"))
        ]
        if not members:
            raise ValueError(f"No CSV price files found inside {price_zip}")
        for member in members:
            ticker = Path(member).stem.upper()
            try:
                with archive.open(member) as file_obj:
                    if member.lower().endswith((".parquet", ".pq")):
                        frame = pd.read_parquet(file_obj)
                    else:
                        frame = pd.read_csv(file_obj)
            except (UnicodeDecodeError, pd.errors.ParserError):
                with archive.open(member) as file_obj:
                    frame = pd.read_csv(file_obj, encoding="latin-1")
            try:
                mapping = price_column_map(frame)
            except ValueError:
                continue
            rename_map = {mapping[key]: key for key in ("date", "open", "close")}
            if mapping["adj_close"] != mapping["close"]:
                rename_map[mapping["adj_close"]] = "adj_close"
            prices = frame.rename(columns=rename_map)
            if "adj_close" not in prices.columns:
                prices["adj_close"] = prices["close"]
            prices = prices[["date", "open", "close", "adj_close"]].copy()
            raw_price_dates = prices["date"].astype(str).str.strip()
            prices["date"] = pd.to_datetime(raw_price_dates, errors="coerce").dt.normalize()
            for column in ("open", "close", "adj_close"):
                prices[column] = pd.to_numeric(prices[column], errors="coerce")
            prices = prices.dropna(subset=["date", "open", "close", "adj_close"])
            prices = prices[prices["date"].between(start, end)].copy()
            if prices.empty:
                continue
            # Apply the adjusted-close factor to open so the next-session intraday target
            # remains split- and dividend-adjusted.
            prices["adj_open"] = prices["open"] * prices["adj_close"] / prices["close"]
            prices["ticker"] = ticker
            pieces.append(prices[["ticker", "date", "adj_open", "adj_close"]])

    if not pieces:
        raise ValueError("No compatible price CSVs were found in the FNSPID price archive")
    prices = pd.concat(pieces, ignore_index=True)
    return prices.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])


def align_next_session(features: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Map each day's news to the next trading session and its open-to-close return."""
    prices = prices.sort_values(["date", "ticker"]).copy()
    prices["forward_return"] = prices["adj_close"] / prices["adj_open"] - 1.0
    targets = prices[["ticker", "date", "forward_return"]].rename(
        columns={"date": "trade_date"}
    )
    aligned = pd.merge_asof(
        features.sort_values(["date", "ticker"]),
        targets.sort_values(["trade_date", "ticker"]),
        left_on="date",
        right_on="trade_date",
        by="ticker",
        direction="forward",
        allow_exact_matches=False,
    )
    return aligned.dropna(subset=["trade_date", "forward_return"])


def newey_west_mean_t(values: pd.Series, max_lags: int = NEWEY_WEST_LAGS) -> float:
    numeric_values = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(numeric_values)
    if n < 2:
        return float("nan")
    residuals = numeric_values - numeric_values.mean()
    long_run_variance = float(np.dot(residuals, residuals) / n)
    lag_count = min(max_lags, n - 1)
    for lag in range(1, lag_count + 1):
        covariance = float(np.dot(residuals[lag:], residuals[:-lag]) / n)
        weight = 1.0 - lag / (lag_count + 1.0)
        long_run_variance += 2.0 * weight * covariance
    variance_of_mean = max(long_run_variance / n, 0.0)
    return float(numeric_values.mean() / np.sqrt(variance_of_mean)) if variance_of_mean else float("nan")


def daily_information_coefficients(
    aligned: pd.DataFrame, min_cross_section: int = MIN_CROSS_SECTION
) -> pd.DataFrame:
    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for trade_date, group in aligned.groupby("trade_date", sort=True):
        group = group.dropna(subset=["signal", "forward_return"])
        if len(group) < min_cross_section or group["signal"].nunique() < 2:
            continue
        directional = group[(group["signal"] != 0) & (group["forward_return"] != 0)]
        hit_rate = (
            float((np.sign(directional["signal"]) == np.sign(directional["forward_return"])).mean())
            if not directional.empty
            else float("nan")
        )
        rows.append(
            {
                "date": pd.Timestamp(trade_date),
                "n_tickers": int(len(group)),
                "ic": float(group["signal"].corr(group["forward_return"], method="pearson")),
                "rank_ic": float(group["signal"].corr(group["forward_return"], method="spearman")),
                "directional_hit_rate": hit_rate,
            }
        )
    return pd.DataFrame(rows)


def summarize_ic(period_name: str, daily: pd.DataFrame) -> dict[str, float | int | str]:
    rank_ic = daily["rank_ic"].dropna()
    ic = daily["ic"].dropna()
    return {
        "period": period_name,
        "sessions": int(len(daily)),
        "mean_daily_ic": float(ic.mean()) if len(ic) else float("nan"),
        "mean_daily_rank_ic": float(rank_ic.mean()) if len(rank_ic) else float("nan"),
        "rank_ic_ir_annualized": (
            float(rank_ic.mean() / rank_ic.std(ddof=1) * np.sqrt(252))
            if len(rank_ic) > 1 and rank_ic.std(ddof=1) > 0
            else float("nan")
        ),
        "rank_ic_newey_west_t": newey_west_mean_t(rank_ic),
        "positive_rank_ic_sessions": (
            float((rank_ic > 0).mean()) if len(rank_ic) else float("nan")
        ),
        "mean_directional_hit_rate": (
            float(daily["directional_hit_rate"].mean()) if len(daily) else float("nan")
        ),
    }


def evaluate(aligned: pd.DataFrame, test_start: pd.Timestamp) -> pd.DataFrame:
    daily = daily_information_coefficients(aligned)
    if daily.empty:
        raise ValueError(
            "No dates have enough cross-sectional observations. Use a broader news universe "
            "or lower MIN_CROSS_SECTION after reviewing coverage."
        )
    test_daily = daily[daily["date"] >= test_start].copy()
    if test_daily.empty:
        raise ValueError(f"No evaluated sessions on or after test start {test_start.date()}")
    summaries = [summarize_ic("retrospective_2020_2023", test_daily)]
    for year, group in test_daily.groupby(test_daily["date"].dt.year, sort=True):
        summaries.append(summarize_ic(str(year), group))
    return pd.DataFrame(summaries)


def simulate_long_short_portfolio(
    aligned: pd.DataFrame, test_start: pd.Timestamp, test_end: pd.Timestamp,
    cost_bps: float = PORTFOLIO_COST_BPS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily dollar-neutral top/bottom signal quintiles, rebalanced at each session."""
    test = aligned[aligned["trade_date"].between(test_start, test_end)].copy()
    daily_rows: list[dict[str, float | int | pd.Timestamp]] = []
    prior_weights: dict[str, float] = {}
    for date, group in test.groupby("trade_date", sort=True):
        group = group.dropna(subset=["signal", "forward_return"]).copy()
        group = group.drop_duplicates("ticker", keep="last")
        if len(group) < 2 * MIN_CROSS_SECTION or group["signal"].nunique() < 2:
            continue
        group["signal_rank"] = group["signal"].rank(method="first", pct=True)
        long_names = group[group["signal_rank"] >= 0.8]
        short_names = group[group["signal_rank"] <= 0.2]
        if long_names.empty or short_names.empty:
            continue
        weights = {ticker: 0.5 / len(long_names) for ticker in long_names["ticker"]}
        weights.update({ticker: -0.5 / len(short_names) for ticker in short_names["ticker"]})
        turnover = sum(abs(weight - prior_weights.get(ticker, 0.0)) for ticker, weight in weights.items())
        turnover += sum(abs(weight) for ticker, weight in prior_weights.items() if ticker not in weights)
        returns = group.set_index("ticker")["forward_return"]
        gross_return = sum(weight * float(returns.get(ticker, 0.0)) for ticker, weight in weights.items())
        cost = turnover * cost_bps / 10_000.0
        daily_rows.append({"date": pd.Timestamp(date), "gross_return": gross_return,
                           "turnover": turnover, "cost": cost,
                           "net_return": gross_return - cost,
                           "long_names": len(long_names), "short_names": len(short_names)})
        prior_weights = weights
    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError("No portfolio sessions met the minimum universe requirement")

    def summarize(returns: pd.Series, label: str,
                  activity: pd.DataFrame | None = None) -> dict[str, float | int | str]:
        activity = daily if activity is None else activity
        returns = returns.astype(float)
        wealth = (1.0 + returns).cumprod()
        years = len(returns) / 252.0
        total_return = float(wealth.iloc[-1] - 1.0)
        cagr = float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and wealth.iloc[-1] > 0 else float("nan")
        volatility = float(returns.std(ddof=1) * np.sqrt(252))
        sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(252)) if returns.std(ddof=1) > 0 else float("nan")
        drawdown = wealth / wealth.cummax() - 1.0
        return {"return_type": label, "sessions": len(returns), "total_return": total_return,
                "cagr": cagr, "annualized_volatility": volatility, "sharpe": sharpe,
                "max_drawdown": float(drawdown.min()),
                "avg_daily_one_way_turnover": float(activity["turnover"].mean() / 2.0),
                "cost_bps_one_way": cost_bps if label == "net" else 0.0}

    summary_rows = [summarize(daily["gross_return"], "gross"),
                    summarize(daily["net_return"], "net")]
    for year, year_daily in daily.groupby(daily["date"].dt.year, sort=True):
        summary_rows.extend([
            {**summarize(year_daily["gross_return"], "gross", year_daily), "period": str(year)},
            {**summarize(year_daily["net_return"], "net", year_daily), "period": str(year)},
        ])
    summary = pd.DataFrame(summary_rows)
    summary["period"] = summary["period"].fillna("all")
    summary = summary[["period", "return_type"] + [column for column in summary.columns
                                                      if column not in {"period", "return_type"}]]
    daily["gross_equity"] = (1 + daily["gross_return"]).cumprod()
    daily["net_equity"] = (1 + daily["net_return"]).cumprod()
    return summary, daily


def simulate_long_only_portfolio(
    aligned: pd.DataFrame, test_start: pd.Timestamp, test_end: pd.Timestamp,
    cost_bps: float = PORTFOLIO_COST_BPS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily equal-weight top signal quintile; uninvested capital remains in cash."""
    test = aligned[aligned["trade_date"].between(test_start, test_end)].copy()
    daily_rows: list[dict[str, float | int | pd.Timestamp]] = []
    prior_weights: dict[str, float] = {}
    for date, group in test.groupby("trade_date", sort=True):
        group = group.dropna(subset=["signal", "forward_return"]).drop_duplicates("ticker", keep="last").copy()
        if len(group) < MIN_CROSS_SECTION or group["signal"].nunique() < 2:
            continue
        group["signal_rank"] = group["signal"].rank(method="first", pct=True)
        selected = group[group["signal_rank"] >= 0.8]
        if selected.empty:
            continue
        weights = {ticker: 1.0 / len(selected) for ticker in selected["ticker"]}
        turnover = sum(abs(weight - prior_weights.get(ticker, 0.0)) for ticker, weight in weights.items())
        turnover += sum(abs(weight) for ticker, weight in prior_weights.items() if ticker not in weights)
        returns = group.set_index("ticker")["forward_return"]
        gross_return = sum(weight * float(returns.get(ticker, 0.0)) for ticker, weight in weights.items())
        cost = turnover * cost_bps / 10_000.0
        daily_rows.append({"date": pd.Timestamp(date), "gross_return": gross_return,
                           "turnover": turnover, "cost": cost,
                           "net_return": gross_return - cost,
                           "long_names": len(selected), "cash_weight": 0.0})
        prior_weights = weights
    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError("No long-only portfolio sessions met the minimum universe requirement")

    def summarize(returns: pd.Series, label: str, activity: pd.DataFrame) -> dict[str, float | int | str]:
        returns = returns.astype(float)
        wealth = (1.0 + returns).cumprod()
        years = len(returns) / 252.0
        std = returns.std(ddof=1)
        return {
            "return_type": label, "sessions": int(len(returns)),
            "total_return": float(wealth.iloc[-1] - 1.0),
            "cagr": float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and wealth.iloc[-1] > 0 else float("nan"),
            "annualized_volatility": float(std * np.sqrt(252)),
            "sharpe": float(returns.mean() / std * np.sqrt(252)) if std > 0 else float("nan"),
            "max_drawdown": float((wealth / wealth.cummax() - 1.0).min()),
            "avg_daily_one_way_turnover": float(activity["turnover"].mean() / 2.0),
            "cost_bps_one_way": cost_bps if label == "net" else 0.0,
        }

    rows = [summarize(daily["gross_return"], "gross", daily),
            summarize(daily["net_return"], "net", daily)]
    for year, year_daily in daily.groupby(daily["date"].dt.year, sort=True):
        rows.extend([
            {**summarize(year_daily["gross_return"], "gross", year_daily), "period": str(year)},
            {**summarize(year_daily["net_return"], "net", year_daily), "period": str(year)},
        ])
    summary = pd.DataFrame(rows)
    summary["period"] = summary["period"].fillna("all")
    summary = summary[["period", "return_type"] + [c for c in summary.columns if c not in {"period", "return_type"}]]
    daily["gross_equity"] = (1 + daily["gross_return"]).cumprod()
    daily["net_equity"] = (1 + daily["net_return"]).cumprod()
    return summary, daily


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train logistic sentiment, score FNSPID headlines, and evaluate daily cross-sectional ICs."
    )
    parser.add_argument("--news", type=Path, default=NEWS_PATH)
    parser.add_argument("--prices", type=Path, default=PRICE_ZIP_PATH)
    parser.add_argument("--features", type=Path, default=FEATURE_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--labeled-news", type=Path, default=LABELS_DATA_PATH)
    parser.add_argument("--portfolio-metrics", type=Path, default=DATA_DIR / "portfolio_metrics.csv")
    parser.add_argument("--portfolio-daily", type=Path, default=DATA_DIR / "portfolio_daily_returns.csv")
    parser.add_argument("--long-only-metrics", type=Path, default=DATA_DIR / "long_only_portfolio_metrics.csv")
    parser.add_argument("--long-only-daily", type=Path, default=DATA_DIR / "long_only_portfolio_daily_returns.csv")
    parser.add_argument("--cost-bps", type=float, default=PORTFOLIO_COST_BPS,
                        help="One-way transaction cost in basis points (default: 10).")
    parser.add_argument("--start", type=pd.Timestamp, default=START_DATE)
    parser.add_argument("--test-start", type=pd.Timestamp, default=TEST_START)
    parser.add_argument("--end", type=pd.Timestamp, default=END_DATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.news, args.prices, args.labeled_news):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Download FNSPID files using the instructions in README.md."
            )
    for output_path in (args.features, args.metrics, args.labels, args.portfolio_metrics, args.portfolio_daily,
                        args.long_only_metrics, args.long_only_daily):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    vectorizer, classifier, excluded, classifier_metrics = train_logistic_classifier(args.labeled_news)
    features = score_news_to_daily_features(args.news, args.start, args.end,
                                            vectorizer, classifier, excluded)
    features.to_csv(args.features, index=False)
    prices = load_prices(args.prices, args.start, args.end + pd.Timedelta(days=10))
    aligned = align_next_session(features, prices)
    aligned = aligned[aligned["trade_date"] <= args.end].copy()
    metrics = evaluate(aligned, args.test_start)
    metrics.to_csv(args.metrics, index=False)
    portfolio_metrics, portfolio_daily = simulate_long_short_portfolio(
        aligned, args.test_start, args.end, cost_bps=args.cost_bps)
    portfolio_metrics.to_csv(args.portfolio_metrics, index=False)
    portfolio_daily.to_csv(args.portfolio_daily, index=False)
    long_metrics, long_daily = simulate_long_only_portfolio(aligned, args.test_start, args.end,
                                                           cost_bps=args.cost_bps)
    long_metrics.to_csv(args.long_only_metrics, index=False)
    long_daily.to_csv(args.long_only_daily, index=False)

    test_rows = aligned[aligned["trade_date"] >= args.test_start]
    test_labels = test_rows[["ticker", "date", "trade_date", "forward_return"]].rename(
        columns={"date": "signal_date", "trade_date": "label_date"}
    )
    test_labels.to_csv(args.labels, index=False)
    print("\n=== Logistic sentiment classifier holdout ===")
    for name, value in classifier_metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")
    print("\n=== FNSPID out-of-sample quant research ===")
    print(f"Signal window: {args.start.date()} to {args.end.date()}")
    print(f"Holdout starts: {args.test_start.date()}")
    print(f"Holdout headlines represented: {int(test_rows['news_count'].sum()):,}")
    print(f"Holdout ticker-days: {len(test_rows):,}")
    print(f"Holdout date range: {test_rows['trade_date'].min().date()} to {test_rows['trade_date'].max().date()}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\n=== Dollar-neutral long/short portfolio ===")
    print("Daily equal-weight top/bottom signal quintiles; 50% gross long / 50% gross short.")
    print(portfolio_metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\n=== Long-only top-quintile portfolio ===")
    print("Daily equal-weight top signal quintile; remaining capital held in cash.")
    print(long_metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved daily logistic sentiment features to {args.features}")
    print(f"Saved quant metrics to {args.metrics}")
    print(f"Saved separate holdout return labels to {args.labels}")
    print(f"Saved portfolio metrics to {args.portfolio_metrics}")
    print(f"Saved daily portfolio returns to {args.portfolio_daily}")
    print(f"Saved long-only portfolio metrics to {args.long_only_metrics}")
    print(f"Saved daily long-only returns to {args.long_only_daily}")


if __name__ == "__main__":
    main()
