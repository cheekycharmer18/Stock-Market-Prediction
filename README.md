"""
Stock Market Prediction (Python, Scikit-learn, Pandas)
------------------------------------------------------
Forecasts next-day stock price direction (Up = 1 / Down = 0) from historical
market data using feature engineering and machine-learning classifiers.

Dataset columns: Date, Open, High, Low, Close, Volume, RSI, MACD, Sentiment, Target
(Target = 1 if tomorrow's Close is higher than today's Close, else 0)

Run:  python stock_market_prediction.py
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plots to pop up in a window
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_PATH = "stock_market_data_large.csv"


# ---------------------------------------------------------------------------
# 1. Load and clean data
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    df = df.ffill().dropna()
    print(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns "
          f"({df['Date'].min().date()} to {df['Date'].max().date()})")
    print("Class balance:\n", df["Target"].value_counts(normalize=True).round(3), "\n")
    return df


# ---------------------------------------------------------------------------
# 2. Feature engineering (only uses information available up to day t)
#    NOTE: this dataset contains zero/negative Close values, so percentage
#    returns are invalid. Features use price DIFFERENCES scaled by the average
#    daily range (ATR-style) instead of dividing by price.
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    eps = 1e-9

    # Daily range and a stable volatility scale (Average True Range style)
    d["Range"] = d["High"] - d["Low"]
    d["ATR_14"] = d["Range"].rolling(14).mean()
    scale = d["ATR_14"] + eps

    # Price changes (scaled by ATR so they are comparable across the series)
    d["Diff_1d"] = d["Close"].diff() / scale
    d["Diff_5d"] = d["Close"].diff(5) / scale
    d["Diff_10d"] = d["Close"].diff(10) / scale
    d["Range_Scaled"] = d["Range"] / scale
    d["OC_Change"] = (d["Close"] - d["Open"]) / scale
    d["Gap"] = (d["Open"] - d["Close"].shift(1)) / scale

    # Moving averages and trend
    for w in (5, 10, 20, 50):
        d[f"SMA_{w}"] = d["Close"].rolling(w).mean()
        d[f"Close_vs_SMA_{w}"] = (d["Close"] - d[f"SMA_{w}"]) / scale
    d["EMA_12"] = d["Close"].ewm(span=12, adjust=False).mean()
    d["EMA_26"] = d["Close"].ewm(span=26, adjust=False).mean()
    d["EMA_Diff"] = (d["EMA_12"] - d["EMA_26"]) / scale
    d["SMA_5_vs_20"] = (d["SMA_5"] - d["SMA_20"]) / scale

    # Volatility of daily price changes
    daily_diff = d["Close"].diff()
    d["Volatility_5d"] = daily_diff.rolling(5).std() / scale
    d["Volatility_20d"] = daily_diff.rolling(20).std() / scale

    # Bollinger Bands position (ratio of price differences, safe for any price)
    std20 = d["Close"].rolling(20).std() + eps
    d["BB_Position"] = (d["Close"] - (d["SMA_20"] - 2 * std20)) / (4 * std20)

    # Volume features
    d["Volume_Change"] = d["Volume"].pct_change()
    d["Volume_vs_Avg20"] = d["Volume"] / d["Volume"].rolling(20).mean() - 1

    # Momentum / indicator dynamics (RSI, MACD, Sentiment come with the data)
    d["RSI_Change"] = d["RSI"].diff()
    d["MACD_Change"] = d["MACD"].diff()
    d["Sentiment_MA5"] = d["Sentiment"].rolling(5).mean()

    # Lagged features capture short-term memory in the series
    for lag in (1, 2, 3, 5):
        d[f"Diff_lag{lag}"] = d["Diff_1d"].shift(lag)
    for lag in (1, 2):
        d[f"RSI_lag{lag}"] = d["RSI"].shift(lag)
        d[f"Sentiment_lag{lag}"] = d["Sentiment"].shift(lag)

    d = d.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return d


def get_feature_columns(d: pd.DataFrame) -> list:
    # Drop identifiers, label, and raw absolute price levels (non-stationary)
    exclude = {"Date", "Target", "Open", "High", "Low", "Close", "Volume",
               "SMA_5", "SMA_10", "SMA_20", "SMA_50", "EMA_12", "EMA_26",
               "Range", "ATR_14"}
    return [c for c in d.columns if c not in exclude]


# ---------------------------------------------------------------------------
# 3. Chronological train/test split (never shuffle time series)
# ---------------------------------------------------------------------------
def time_split(d: pd.DataFrame, features: list, test_size: float = 0.2):
    split = int(len(d) * (1 - test_size))
    train, test = d.iloc[:split], d.iloc[split:]
    return (train[features], test[features],
            train["Target"], test["Target"], train["Date"], test["Date"])


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=20,
            n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=RANDOM_STATE),
    }


def evaluate(models, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    tscv = TimeSeriesSplit(n_splits=5)
    rows, fitted = [], {}
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=tscv, scoring="accuracy")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "CV Accuracy": cv.mean(),
            "Test Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
        })
        fitted[name] = (model, pred, proba)
    results = pd.DataFrame(rows).set_index("Model").round(4)
    return results, fitted


# ---------------------------------------------------------------------------
# 5. Visualisation
# ---------------------------------------------------------------------------
def plot_all(d, features, fitted, results, y_test, test_dates, X_test):
    best_name = results["ROC-AUC"].idxmax()
    best_model, best_pred, _ = fitted[best_name]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # (a) Price history with train/test boundary
    ax = axes[0, 0]
    ax.plot(d["Date"], d["Close"], lw=0.8)
    ax.axvline(test_dates.iloc[0], color="red", ls="--", label="Train / Test split")
    ax.set_title("Close Price History")
    ax.legend()

    # (b) Model comparison
    ax = axes[0, 1]
    results[["Test Accuracy", "F1", "ROC-AUC"]].plot(kind="bar", ax=ax)
    ax.axhline(0.5, color="grey", ls="--", lw=1, label="Random guess")
    ax.set_title("Model Comparison (Test Set)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    ax.legend()

    # (c) Confusion matrix for the best model
    ax = axes[1, 0]
    cm = confusion_matrix(y_test, best_pred)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Down", "Up"])
    ax.set_yticks([0, 1], ["Down", "Up"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix: {best_name}")

    # (d) Feature importance (tree models) or coefficients (logistic regression)
    ax = axes[1, 1]
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=features)
    else:
        imp = pd.Series(np.abs(best_model.named_steps["clf"].coef_[0]), index=features)
    imp.sort_values().tail(12).plot(kind="barh", ax=ax)
    ax.set_title(f"Top Features: {best_name}")

    plt.tight_layout()
    plt.savefig("stock_prediction_results.png", dpi=150)
    print("Saved plot -> stock_prediction_results.png")


def backtest(d, test_dates, pred):
    """Long when the model says Up, flat otherwise. P&L is measured in price
    points (not %), because the dataset has zero/negative prices."""
    test = d.loc[d["Date"].isin(test_dates)].copy()
    test["Signal"] = pred
    # Signal on day t earns the t -> t+1 price change
    test["Next_Change"] = (d["Close"].shift(-1) - d["Close"]).loc[test.index]
    test["Strategy"] = test["Signal"] * test["Next_Change"]
    test = test.dropna()
    print(f"Backtest (price points) -> Buy & Hold: {test['Next_Change'].sum():.2f} | "
          f"Model Strategy: {test['Strategy'].sum():.2f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = load_data(DATA_PATH)
    d = engineer_features(df)
    features = get_feature_columns(d)
    print(f"Engineered {len(features)} features\n")

    X_train, X_test, y_train, y_test, _, test_dates = time_split(d, features)
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows\n")

    models = build_models()
    results, fitted = evaluate(models, X_train, X_test, y_train, y_test)
    print("=== Model Performance ===")
    print(results.to_string(), "\n")

    best_name = results["ROC-AUC"].idxmax()
    _, best_pred, _ = fitted[best_name]
    print(f"Best model (by ROC-AUC): {best_name}\n")
    print(classification_report(y_test, best_pred, target_names=["Down", "Up"]))

    backtest(d, test_dates, best_pred)
    plot_all(d, features, fitted, results, y_test, test_dates, X_test)


if __name__ == "__main__":
    main()
