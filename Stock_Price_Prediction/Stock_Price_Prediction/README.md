# Stock Price Prediction Using Linear Regression

Upload a company's historical stock data (CSV) and predict its next trading day's closing price.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit web application |
| `model.py` | Cleaning, features, training, evaluation, prediction |
| `charts.py` | Graphs |
| `stock_prediction.py` | Step-by-step terminal version for learning |
| `download_data.py` | Downloads TCS, Infosys and Reliance data |
| `dataset/` | CSV files |

## Setup (VS Code terminal, inside this folder)
    pip install -r requirements.txt
    python download_data.py
    python stock_prediction.py dataset/TCS.csv
    streamlit run app.py

If `pip` or `streamlit` is not recognised, use `python -m pip` and `python -m streamlit`.

**`SAMPLE_practice_data.csv` is made-up random data** for testing only. It is not any company's price.

## CSV format
`Date, Open, High, Low, Close, Volume` (one row per trading day). Use dates as YYYY-MM-DD or DD-MM-YYYY.

## How it works
1. Read the CSV, remove incomplete rows and duplicate dates, sort by date.
2. Inputs: today's Open, High, Low, Close, Volume and the previous 5 closes.
3. Output: the next trading day's close.
4. Oldest 80% for training, newest 20% for testing (not shuffled).
5. Report R², MAE, MSE, RMSE.
6. Retrain on all rows and predict the next day.

Every uploaded company gets its own freshly trained model.

## Reading the results (useful for interviews)
- A high R² does **not** mean the model can beat the market. Tomorrow's price is usually close to
  today's, so R² looks high easily.
- Compare the model's MAE with the "tomorrow = today" MAE. If it is not clearly lower,
  the model has little real predictive value.
- The predicted line often looks like the actual line shifted by one day, for the same reason.
- Stock splits and bonus issues create sudden jumps in unadjusted data and hurt the model.

Educational project only. Not investment advice.
