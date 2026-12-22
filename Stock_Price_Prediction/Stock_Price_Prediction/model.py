"""Data cleaning, feature engineering and Linear Regression.

Used by both stock_prediction.py (terminal) and app.py (web application).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
REQUIRED_COLUMNS = ["Date"] + PRICE_COLUMNS + ["Volume"]
LAGS = 5            # how many previous closing prices the model looks at
MIN_ROWS = 60       # fewer rows than this is too little to train and test


def load_data(source):
    """Read a CSV (file path or uploaded file) and clean it.

    Returns the clean data and a small report of what was changed.
    """
    data = pd.read_csv(source, thousands=",")

    # Accept headers like "close", "CLOSE " or "Date"
    names = {c.lower(): c for c in REQUIRED_COLUMNS}
    data.columns = [names.get(str(c).strip().lower(), str(c).strip()) for c in data.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(
            f"Missing column(s): {', '.join(missing)}. "
            f"The CSV needs: {', '.join(REQUIRED_COLUMNS)}."
        )
    data = data[REQUIRED_COLUMNS].copy()
    rows_read = len(data)

    # Convert data types. Wrong values become empty (NaN / NaT).
    # The first 10 characters of "2025-01-01 00:00:00+05:30" are the date.
    text = data["Date"].astype(str).str.strip()
    iso = text.str.match(r"\d{4}-\d{2}-\d{2}")
    dates = pd.to_datetime(text.where(iso).str[:10], format="%Y-%m-%d", errors="coerce")
    other = pd.to_datetime(text.where(~iso), format="mixed", dayfirst=True, errors="coerce")
    data["Date"] = dates.fillna(other)
    for column in PRICE_COLUMNS + ["Volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Remove incomplete rows, impossible prices and repeated dates
    data = data.dropna()
    data = data[(data[PRICE_COLUMNS] > 0).all(axis=1)]
    incomplete = rows_read - len(data)
    before = len(data)
    data = data.drop_duplicates(subset="Date", keep="last")
    duplicates = before - len(data)

    data = data.sort_values("Date").reset_index(drop=True)
    if len(data) < MIN_ROWS:
        raise ValueError(f"Only {len(data)} usable rows. At least {MIN_ROWS} are needed.")

    report = {"rows_read": rows_read, "incomplete_removed": incomplete,
              "duplicates_removed": duplicates, "rows_used": len(data)}
    return data, report


def create_features(data):
    """Inputs (X): today's prices, volume and previous closes. Target (y): next day's close."""
    table = data.copy()
    for lag in range(1, LAGS + 1):
        table[f"Close_{lag}_days_ago"] = table["Close"].shift(lag)
    table["Target"] = table["Close"].shift(-1)
    table["Target_Date"] = table["Date"].shift(-1)

    features = PRICE_COLUMNS + ["Volume"] + [f"Close_{i}_days_ago" for i in range(1, LAGS + 1)]
    table = table.dropna(subset=features)
    latest = table.iloc[[-1]]                    # newest day: its "tomorrow" is unknown
    labelled = table.dropna(subset=["Target"])
    return labelled, latest, features


def run_prediction(data, test_size=0.2):
    """Train on the older data, test on the newer data, then predict the next day."""
    labelled, latest, features = create_features(data)

    # Time series: never shuffle, otherwise the model learns from the future
    split = int(len(labelled) * (1 - test_size))
    train, test = labelled.iloc[:split], labelled.iloc[split:]

    model = LinearRegression()
    model.fit(train[features], train["Target"])
    predicted = model.predict(test[features])
    actual = test["Target"].to_numpy()

    mse = mean_squared_error(actual, predicted)
    metrics = {"R2": r2_score(actual, predicted),
               "MAE": mean_absolute_error(actual, predicted),
               "MSE": mse,
               "RMSE": float(np.sqrt(mse))}

    # Simple comparison: "tomorrow's price = today's price"
    baseline_mae = mean_absolute_error(actual, test["Close"])

    results = pd.DataFrame({"Date": test["Target_Date"].to_numpy(),
                            "Actual_Price": actual,
                            "Predicted_Price": predicted})
    results["Error"] = results["Actual_Price"] - results["Predicted_Price"]

    # For the real forecast, learn from all the data including the newest
    final_model = LinearRegression().fit(labelled[features], labelled["Target"])
    next_price = float(final_model.predict(latest[features])[0])

    return {"metrics": metrics, "baseline_mae": baseline_mae, "results": results,
            "next_price": next_price, "last_close": float(latest["Close"].iloc[0]),
            "last_date": latest["Date"].iloc[0],
            "train_rows": len(train), "test_rows": len(test)}
