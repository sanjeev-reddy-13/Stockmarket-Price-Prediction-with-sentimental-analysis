import pandas as pd
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="Stock Prediction Dashboard", layout="wide")


def format_money(value):
    if value is None or pd.isna(value):
        return "n/a"
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    return f"{value:.2f}"


def render_result(result):
    snapshot = result.snapshot
    feature_df = result.feature_df.copy()
    feature_df["Timestamp"] = pd.to_datetime(feature_df["Timestamp"])

    top1, top2, top3, top4, top5 = st.columns(5)
    top1.metric("Current close", f"{result.current_close:.2f}")
    top2.metric("Predicted next", f"{result.predicted_next_close:.2f}")
    top3.metric("Expected move", f"{result.expected_move_pct:.2f}%")
    top4.metric("Signal", result.signal)
    top5.metric("News sentiment", f"{result.latest_news_sentiment:.3f}")

    st.subheader(f"{snapshot.name} ({snapshot.symbol})")
    info1, info2, info3 = st.columns(3)
    info1.write(f"Sector: {snapshot.sector}")
    info1.write(f"Industry: {snapshot.industry}")
    info1.write(f"Market cap: {format_money(snapshot.market_cap)}")
    info2.write(f"Current price: {format_money(snapshot.current_price)}")
    info2.write(f"Previous close: {format_money(snapshot.previous_close)}")
    info2.write(f"52-week high: {format_money(snapshot.fifty_two_week_high)}")
    info3.write(f"52-week low: {format_money(snapshot.fifty_two_week_low)}")
    info3.write(f"Trailing PE: {snapshot.trailing_pe if snapshot.trailing_pe is not None else 'n/a'}")
    info3.write(f"Dividend yield: {snapshot.dividend_yield if snapshot.dividend_yield is not None else 'n/a'}")

    if snapshot.summary:
        st.markdown("**Business summary**")
        st.write(snapshot.summary[:800] + ("..." if len(snapshot.summary) > 800 else ""))

    chart = go.Figure()
    chart.add_trace(
        go.Scatter(
            x=feature_df["Timestamp"],
            y=feature_df["Close"],
            mode="lines",
            name="Actual close",
        )
    )

    forecast_df = pd.DataFrame(result.forecast, columns=["Timestamp", "PredictedClose"])
    if not forecast_df.empty:
        chart.add_trace(
            go.Scatter(
                x=forecast_df["Timestamp"],
                y=forecast_df["PredictedClose"],
                mode="lines+markers",
                name="Forecast",
            )
        )

    chart.update_layout(
        title="Price history and forecast",
        xaxis_title="Time",
        yaxis_title="Price",
        template="plotly_white",
    )
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Model comparison")
    scores_df = pd.DataFrame(result.train_output["scores"]).T.reset_index()
    scores_df = scores_df.rename(columns={"index": "Model"})
    st.dataframe(scores_df, use_container_width=True, hide_index=True)
    st.write(f"Best model: `{result.train_output['best_name']}`")

    best_model = result.train_output["best_model"]
    feature_columns = result.train_output["feature_columns"]
    if hasattr(best_model, "feature_importances_"):
        importance_df = pd.DataFrame(
            {
                "Feature": feature_columns,
                "Importance": best_model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        st.subheader("Feature importance")
        st.bar_chart(importance_df.set_index("Feature"))

    st.subheader("Recent news")
    if result.news_df.empty:
        st.info("No recent news found for the selected lookback period.")
    else:
        news_df = result.news_df.copy()
        if "sentiment_score" in news_df.columns:
            news_df["sentiment_score"] = news_df["sentiment_score"].round(3)
        news_df["published_at"] = pd.to_datetime(news_df["published_at"]).dt.strftime("%Y-%m-%d %H:%M")
        columns = ["published_at", "title", "summary"]
        if "sentiment_score" in news_df.columns:
            columns.append("sentiment_score")
        st.dataframe(news_df[columns], use_container_width=True, hide_index=True)


st.title("Stock Prediction Dashboard")
st.caption("Simple multi-model pipeline using RandomForest, GradientBoosting, and XGBoost.")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    symbol = col1.text_input("Ticker", value="RELIANCE.NS").upper().strip()
    period = col2.selectbox("History period", ["1mo", "3mo", "6mo", "1y"], index=2)
    interval = col3.selectbox("Candle interval", ["1d", "1h"], index=0)

    col4, col5 = st.columns(2)
    news_days = col4.slider("News lookback days", min_value=3, max_value=30, value=14)
    future_steps = col5.slider("Forecast steps", min_value=1, max_value=7, value=3)

    submitted = st.form_submit_button("Run prediction", use_container_width=True)

st.info("Examples: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `AAPL`, `MSFT`")

if submitted:
    try:
        with st.spinner("Downloading data and training models..."):
            from stocks_prediction import run_realtime_prediction

            result = run_realtime_prediction(
                symbol=symbol,
                market_period=period,
                market_interval=interval,
                news_lookback_days=news_days,
                future_steps=future_steps,
            )
        render_result(result)
    except Exception as exc:
        st.error(f"Unable to build the prediction right now: {exc}")
        st.exception(exc)
else:
    st.write("Choose a stock and click `Run prediction`.")
