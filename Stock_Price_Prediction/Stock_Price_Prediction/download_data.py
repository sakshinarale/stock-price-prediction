"""Download real data from Yahoo Finance (needs internet).

Run:  python download_data.py
"""
from pathlib import Path

import yfinance as yf

companies = {"TCS": "TCS.NS", "Infosys": "INFY.NS", "Reliance": "RELIANCE.NS"}
Path("dataset").mkdir(exist_ok=True)

for name, symbol in companies.items():
    data = yf.Ticker(symbol).history(period="5y", interval="1d")
    if data.empty:
        print(f"{name}: nothing downloaded. Check internet and try again.")
        continue
    data[["Open", "High", "Low", "Close", "Volume"]].to_csv(f"dataset/{name}.csv", index_label="Date")
    print(f"{name}: saved {len(data)} rows to dataset/{name}.csv")
