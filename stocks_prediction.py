"""
Simple multi-model stock prediction with company information.

This module keeps the logic easy to follow:
- download price history from Yahoo Finance
- build a few technical features
- train three regressors: RandomForest, GradientBoosting, XGBoost
- choose the best model by R2 score
- predict the next close and a short forward path
- return company information and recent news for display
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from xgboost import XGBRegressor


DEFAULT_SYMBOL = "RELIANCE.NS"
DEFAULT_PERIOD = "6mo"
DEFAULT_INTERVAL = "1d"
DEFAULT_FORECAST_STEPS = 3
RANDOM_SEED = 42


@dataclass
class CompanyInfo:
    symbol: str
    name: str
    sector: str
    industry: str
    market_cap: float | None
    current_price: float | None
    previous_close: float | None
    fifty_two_week_high: float | None
    fifty_two_week_low: float | None
    trailing_pe: float | None
    dividend_yield: float | None
    summary: str


@dataclass
class PredictionResult:
    snapshot: CompanyInfo
    market_df: pd.DataFrame
    feature_df: pd.DataFrame
    news_df: pd.DataFrame
    train_output: dict[str, object]
    latest_news_sentiment: float
    current_close: float
    predicted_next_close: float
    expected_move_pct: float
    signal: str
    forecast: list[tuple[pd.Timestamp, float]]


def fetch_market_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No market data found for {symbol}.")

    df = df.reset_index()
    time_column = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={time_column: "Timestamp"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.tz_localize(None)
    return df[["Timestamp", "Open", "High", "Low", "Close", "Volume"]].copy()


def fetch_company_info(symbol: str, market_df: pd.DataFrame) -> CompanyInfo:
    ticker = yf.Ticker(symbol)
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    current_close = float(market_df["Close"].iloc[-1])
    previous_close = float(market_df["Close"].iloc[-2]) if len(market_df) > 1 else current_close

    return CompanyInfo(
        symbol=info.get("symbol", symbol),
        name=info.get("longName") or info.get("shortName") or symbol,
        sector=info.get("sector", "Unknown"),
        industry=info.get("industry", "Unknown"),
        market_cap=info.get("marketCap"),
        current_price=current_close,
        previous_close=previous_close,
        fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
        fifty_two_week_low=info.get("fiftyTwoWeekLow"),
        trailing_pe=info.get("trailingPE"),
        dividend_yield=info.get("dividendYield"),
        summary=info.get("longBusinessSummary", ""),
    )


def fetch_company_news(symbol: str, lookback_days: int) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    items = getattr(ticker, "news", None) or []
    cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=lookback_days)
    rows = []

    for item in items:
        published_ts = item.get("providerPublishTime")
        published_at = None
        if published_ts:
            published_at = pd.to_datetime(published_ts, unit="s", utc=True).tz_localize(None)
            if published_at < cutoff:
                continue

        content = item.get("content") or {}
        rows.append(
            {
                "published_at": published_at,
                "title": item.get("title", ""),
                "summary": content.get("summary", ""),
            }
        )

    news_df = pd.DataFrame(rows, columns=["published_at", "title", "summary"])
    if news_df.empty:
        return news_df
    return news_df.sort_values("published_at", ascending=False).reset_index(drop=True)


def score_news_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    if news_df.empty:
        return news_df.copy()

    analyzer = SentimentIntensityAnalyzer()
    scored = news_df.copy()
    scored["text"] = (
        scored["title"].fillna("").astype(str).str.strip() + ". " +
        scored["summary"].fillna("").astype(str).str.strip()
    ).str.strip()
    scored["sentiment_score"] = scored["text"].apply(
        lambda text: analyzer.polarity_scores(text)["compound"] if text else 0.0
    )
    return scored


def add_news_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    if news_df.empty:
        return pd.DataFrame(columns=["Date", "news_sentiment", "news_count"])

    scored = score_news_sentiment(news_df)
    scored["Date"] = pd.to_datetime(scored["published_at"]).dt.date

    daily_sentiment = (
        scored.groupby("Date")
        .agg(
            news_sentiment=("sentiment_score", "mean"),
            news_count=("sentiment_score", "size"),
        )
        .reset_index()
    )
    return daily_sentiment


def build_features(market_df: pd.DataFrame, news_df: pd.DataFrame) -> pd.DataFrame:
    df = market_df.copy()
    df["Date"] = pd.to_datetime(df["Timestamp"]).dt.date
    daily_sentiment = add_news_sentiment(news_df)
    df = df.merge(daily_sentiment, on="Date", how="left")
    df["news_sentiment"] = df["news_sentiment"].fillna(0.0)
    df["news_count"] = df["news_count"].fillna(0.0)
    df["close_lag_1"] = df["Close"].shift(1)
    df["close_lag_2"] = df["Close"].shift(2)
    df["return_1"] = df["Close"].pct_change()
    df["return_3"] = df["Close"].pct_change(3)
    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_10"] = df["Close"].rolling(10).mean()
    df["volume_change"] = df["Volume"].pct_change()
    df["price_range"] = df["High"] - df["Low"]
    df["target"] = df["Close"].shift(-1)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna().reset_index(drop=True)


def train_models(feature_df: pd.DataFrame) -> dict[str, object]:
    feature_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "close_lag_1",
        "close_lag_2",
        "return_1",
        "return_3",
        "ma_5",
        "ma_10",
        "volume_change",
        "price_range",
        "news_sentiment",
        "news_count",
    ]

    X = feature_df[feature_columns]
    y = feature_df["target"]
    X = X.replace([np.inf, -np.inf], np.nan)
    valid_rows = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    test_size = max(5, int(len(X) * 0.2))
    if len(X) <= test_size + 5:
        raise ValueError("Not enough data to train the model.")

    X_train = X.iloc[:-test_size]
    X_test = X.iloc[-test_size:]
    y_train = y.iloc[:-test_size]
    y_test = y.iloc[-test_size:]

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            random_state=RANDOM_SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_SEED,
            verbosity=0,
        ),
    }

    scores: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, object] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        scores[name] = {
            "MAE": float(mean_absolute_error(y_test, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predicted))),
            "R2": float(r2_score(y_test, predicted)),
        }
        fitted_models[name] = model

    best_name = max(scores, key=lambda model_name: scores[model_name]["R2"])
    return {
        "feature_columns": feature_columns,
        "scores": scores,
        "best_name": best_name,
        "best_model": fitted_models[best_name],
    }


def build_next_row(history: pd.DataFrame, next_close: float) -> pd.DataFrame:
    last = history.iloc[-1].copy()
    step = history["Timestamp"].iloc[-1] - history["Timestamp"].iloc[-2]

    next_row = last.copy()
    next_row["Timestamp"] = last["Timestamp"] + step
    next_row["Open"] = last["Close"]
    next_row["High"] = max(last["Close"], next_close)
    next_row["Low"] = min(last["Close"], next_close)
    next_row["Close"] = next_close
    next_row["Volume"] = last["Volume"]
    next_row["close_lag_1"] = last["Close"]
    next_row["close_lag_2"] = last["close_lag_1"]
    next_row["return_1"] = (next_close - last["Close"]) / last["Close"] if last["Close"] else 0.0
    third_close = history["Close"].iloc[-3] if len(history) >= 3 else last["Close"]
    next_row["return_3"] = (next_close - third_close) / third_close if third_close else 0.0
    next_row["ma_5"] = pd.concat([history["Close"], pd.Series([next_close])], ignore_index=True).iloc[-5:].mean()
    next_row["ma_10"] = pd.concat([history["Close"], pd.Series([next_close])], ignore_index=True).iloc[-10:].mean()
    next_row["volume_change"] = 0.0
    next_row["price_range"] = next_row["High"] - next_row["Low"]
    next_row["Date"] = next_row["Timestamp"].date()
    next_row["news_sentiment"] = last.get("news_sentiment", 0.0)
    next_row["news_count"] = 0.0
    next_row["target"] = np.nan
    return pd.DataFrame([next_row])


def build_forecast(model, feature_columns: list[str], feature_df: pd.DataFrame, steps: int) -> list[tuple[pd.Timestamp, float]]:
    working = feature_df.copy()
    forecast: list[tuple[pd.Timestamp, float]] = []

    for _ in range(steps):
        next_close = float(model.predict(working.iloc[[-1]][feature_columns])[0])
        next_row = build_next_row(working, next_close)
        forecast.append((next_row["Timestamp"].iloc[0], next_close))
        working = pd.concat([working, next_row], ignore_index=True)

    return forecast


def run_realtime_prediction(
    symbol: str = DEFAULT_SYMBOL,
    market_period: str = DEFAULT_PERIOD,
    market_interval: str = DEFAULT_INTERVAL,
    news_lookback_days: int = 14,
    future_steps: int = DEFAULT_FORECAST_STEPS,
) -> PredictionResult:
    market_df = fetch_market_data(symbol, market_period, market_interval)
    snapshot = fetch_company_info(symbol, market_df)
    news_df = score_news_sentiment(fetch_company_news(symbol, news_lookback_days))
    feature_df = build_features(market_df, news_df)
    train_output = train_models(feature_df)

    feature_columns = train_output["feature_columns"]
    best_model = train_output["best_model"]
    current_close = float(feature_df["Close"].iloc[-1])
    latest_news_sentiment = float(feature_df["news_sentiment"].iloc[-1])
    predicted_next_close = float(best_model.predict(feature_df.iloc[[-1]][feature_columns])[0])
    expected_move_pct = ((predicted_next_close - current_close) / current_close) * 100 if current_close else 0.0
    signal = "Bullish" if predicted_next_close >= current_close else "Bearish"

    forecast = build_forecast(
        model=best_model,
        feature_columns=feature_columns,
        feature_df=feature_df,
        steps=future_steps,
    )

    return PredictionResult(
        snapshot=snapshot,
        market_df=market_df,
        feature_df=feature_df,
        news_df=news_df,
        train_output=train_output,
        latest_news_sentiment=latest_news_sentiment,
        current_close=current_close,
        predicted_next_close=predicted_next_close,
        expected_move_pct=expected_move_pct,
        signal=signal,
        forecast=forecast,
    )


def run_prediction(
    symbol: str = DEFAULT_SYMBOL,
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    forecast_steps: int = DEFAULT_FORECAST_STEPS,
) -> PredictionResult:
    return run_realtime_prediction(
        symbol=symbol,
        market_period=period,
        market_interval=interval,
        future_steps=forecast_steps,
    )


def format_money(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    return f"{value:.2f}"


def main():
    result = run_realtime_prediction()
    print(f"Company: {result.snapshot.name} ({result.snapshot.symbol})")
    print(f"Current close: {result.current_close:.2f}")
    print(f"Predicted next close: {result.predicted_next_close:.2f}")
    print(f"Expected move: {result.expected_move_pct:.2f}%")
    print(f"Signal: {result.signal}")
    print(f"Best model: {result.train_output['best_name']}")
    print("Scores:", result.train_output["scores"])


if __name__ == "__main__":
    main()
