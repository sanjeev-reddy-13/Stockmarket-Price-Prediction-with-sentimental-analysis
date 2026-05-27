"""
stock_sentiment_predict.py
End-to-end pipeline:
- Get stock data with yfinance
- Scrape or load recent tweets (custom scraper)
- Sentiment analysis with transformers (CardiffNLP twitter-roberta)
- Feature engineering
- Train RandomForest / XGBoost / GradientBoost
- Train LSTM (Keras) for time-series comparison
- Evaluate and predict future stock prices
"""

# -----------------------
# REQUIREMENTS
# -----------------------
# pip install yfinance pandas numpy matplotlib plotly transformers
# pip install scikit-learn xgboost tensorflow==2.14.1 tqdm pyarrow
# -----------------------

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from tqdm import tqdm

# Sentiment model
from transformers import pipeline

# ML models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Import your custom tweet scraper
try:
    from tweet_scraper import scrape_recent_tweets
except Exception:
    # Fallback stub when tweet_scraper isn't installed or cannot be resolved.
    # This will load a local <stock>_tweets.parquet if present, otherwise return
    # an empty DataFrame so the main script can exit gracefully with a clear message.
    def scrape_recent_tweets(stock, max_tweets=500, scrolls=15):
        import os
        fname = f"{stock.lower()}_tweets.parquet"
        if os.path.exists(fname):
            return pd.read_parquet(fname)
        # Return an empty DataFrame with expected columns to allow the main script
        # to detect "no tweets" and exit with a clear message.
        return pd.DataFrame(columns=["Tweet Id", "Text", "Datetime"])

# -----------------------
# USER CONFIG
# -----------------------
STOCK = "CLX"  # Example stock symbol
TWEET_PARQUET = f"{STOCK.lower()}_tweets.parquet"
TWEET_SCRAPE = True  # Set False to skip scraping
MAX_TWEETS = 500
FUTURE_DAYS = 5
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# -----------------------
# STEP 0: Load stock history
# -----------------------
print("📊 Downloading stock history:", STOCK)
tkr = yf.Ticker(STOCK)
hist = tkr.history(period="3y")
if hist.empty:
    raise SystemExit("No stock history found. Check symbol or network.")
print("✅ Stock history rows:", len(hist))

# -----------------------
# STEP 1: Get tweets (custom scraper)
# -----------------------
if os.path.exists(TWEET_PARQUET) and not TWEET_SCRAPE:
    print("📂 Loading tweets from:", TWEET_PARQUET)
    tweet_df = pd.read_parquet(TWEET_PARQUET)
else:
    print("🐦 Scraping recent tweets...")
    tweet_df = scrape_recent_tweets(STOCK, max_tweets=MAX_TWEETS, scrolls=15)
    tweet_df.to_parquet(TWEET_PARQUET)
    print("✅ Scraped tweets:", len(tweet_df))

if tweet_df.empty:
    raise SystemExit("No tweets collected. Try changing stock symbol or scrape settings.")

# -----------------------
# STEP 2: Sentiment analysis
# -----------------------
print("🤖 Loading sentiment model (CardiffNLP twitter-roberta)...")
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
sentiment_task = pipeline(
    "sentiment-analysis",
    model=model_name,
    device=0 if tf.config.list_physical_devices('GPU') else -1
)

print("🔍 Running sentiment analysis on tweets...")
sent_results = {}
for idx, row in tqdm(tweet_df.iterrows(), total=len(tweet_df)):
    txt = str(row["Text"])
    try:
        out = sentiment_task(txt, truncation=True)
    except Exception:
        out = sentiment_task(txt[:512])
    sent_results[row["Tweet Id"]] = out[0]

sent_df = pd.DataFrame.from_dict(sent_results, orient="index")
if not {"label", "score"}.issubset(sent_df.columns):
    sent_df = pd.DataFrame(
        [{"label": v.get("label"), "score": v.get("score")} for v in sent_results.values()],
        index=sent_results.keys()
    )

sent_df.index.name = "Tweet Id"
sent_df = sent_df.reset_index().set_index("Tweet Id").join(tweet_df.set_index("Tweet Id"))

def normalized_score(row):
    lbl, sc = row["label"].lower(), row["score"]
    if lbl.startswith("neg"):
        return -sc
    if lbl.startswith("neu"):
        return 0.0
    return sc

sent_df["score_"] = sent_df.apply(normalized_score, axis=1)
sent_df["Date"] = pd.to_datetime(sent_df["Datetime"]).dt.date
sent_daily = sent_df.groupby("Date")["score_"].mean().rename("sentiment")

# -----------------------
# STEP 3: Merge sentiment with stock data
# -----------------------
stock_df = hist.reset_index()
stock_df["Date"] = stock_df["Date"].dt.date
stock_df = stock_df.set_index("Date")

sent_and_stock = pd.merge(sent_daily.to_frame(), stock_df, left_index=True, right_index=True, how="inner")
print("✅ Merged rows (sentiment + stock):", len(sent_and_stock))

# -----------------------
# STEP 4: Feature engineering
# -----------------------
df = sent_and_stock.copy().sort_index()
df["MA5"] = df["Close"].rolling(5).mean()
df["MA10"] = df["Close"].rolling(10).mean()
df["Return"] = df["Close"].pct_change()
df["Sentiment_Lag1"] = df["sentiment"].shift(1)
df["Sentiment_Lag2"] = df["sentiment"].shift(2)
df["Vol_Change"] = df["Volume"].pct_change()
df["Target"] = df["Close"].shift(-1)
df = df.dropna()

features = ["Close", "MA5", "MA10", "Return", "sentiment",
            "Sentiment_Lag1", "Sentiment_Lag2", "Vol_Change", "Volume"]

X, y = df[features], df["Target"]

# -----------------------
# STEP 5: Train Models
# -----------------------
test_size = int(0.2 * len(X))
X_train, X_test = X.iloc[:-test_size], X.iloc[-test_size:]
y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED),
    "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=RANDOM_SEED, verbosity=0),
    "GradientBoost": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=RANDOM_SEED),
}

results = {}
for name, model in models.items():
    print(f"⚙️ Training {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"{name}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")

# -----------------------
# STEP 6: Model comparison
# -----------------------
print("\n📈 Model comparison:")
for k, v in results.items():
    print(f"{k:12s}  MAE={v['MAE']:.4f}  RMSE={v['RMSE']:.4f}  R2={v['R2']:.4f}")

best_model_name = max(results, key=lambda k: results[k]["R2"])
best_model = models[best_model_name]
print("\n🏆 Best model:", best_model_name)

# -----------------------
# STEP 7: Rolling forecast
# -----------------------
last_known = df.iloc[-5:].copy()
future_rows, current_block = [], last_known.copy()

for day in range(FUTURE_DAYS):
    last = current_block.iloc[-1].copy()
    ma5 = current_block["Close"].iloc[-5:].mean()
    ma10 = current_block["Close"].iloc[-10:].mean()

    x_in = pd.DataFrame([[last["Close"], ma5, ma10, last["Return"], last["sentiment"],
                          last["Sentiment_Lag1"], last["Sentiment_Lag2"],
                          last["Vol_Change"], last["Volume"]]], columns=features)
    pred_price = best_model.predict(scaler.transform(x_in))[0]

    new_row = last.copy()
    new_row["Close"] = pred_price
    new_row["MA5"], new_row["MA10"] = ma5, ma10
    new_row["Return"] = (pred_price - last["Close"]) / last["Close"] if last["Close"] != 0 else 0
    new_row["Sentiment_Lag2"] = new_row["Sentiment_Lag1"]
    new_row["Sentiment_Lag1"] = new_row["sentiment"]
    new_row.name = (pd.to_datetime(current_block.index[-1]) + pd.Timedelta(days=1)).date()
    current_block = pd.concat([current_block, pd.DataFrame([new_row])])
    future_rows.append((new_row.name, pred_price))

print("\n📅 Future predictions:")
for d, p in future_rows:
    print(f"{d} -> {p:.2f}")

# -----------------------
# STEP 8: Plot Results
# -----------------------
plt.figure(figsize=(14,6))
n_plot = min(100, len(df))
plt.plot(df.index[-n_plot:], df["Close"].iloc[-n_plot:], label="Actual Close")
plt.plot(y_test.index, best_model.predict(X_test_scaled), label=f"{best_model_name} Predicted (Test)", color="orange")
plt.plot([r[0] for r in future_rows], [r[1] for r in future_rows],
         label="Future Predictions", color="green", linestyle="--", marker="o")
plt.title(f"{STOCK} Close Price: Actual vs Predicted (with Sentiment Features)")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.show()

print("\n✅ Done.")
if __name__ == "__main__":
    print("✅ Script executed successfully!")
