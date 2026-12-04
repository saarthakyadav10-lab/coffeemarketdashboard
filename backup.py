"""Run once (and whenever you want fresher backup data):  python save_backup.py
Saves the four price series to data/prices.csv so the dashboard still works if Yahoo blocks Streamlit Cloud."""
from pathlib import Path
import pandas as pd
import yfinance as yf

TICKERS = {"Arabica": "KC=F", "USD_BRL": "BRL=X", "USD_VND": "VND=X", "DXY": "DX-Y.NYB"}
out = {}
for name, tkr in TICKERS.items():
    df = yf.download(tkr, start="2015-01-01", auto_adjust=False, progress=False, threads=False)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    print(f"{name}: {len(close)} rows")
    out[name] = close
Path("data").mkdir(exist_ok=True)
pd.DataFrame(out).sort_index().to_csv("data/prices.csv")
print("Saved data/prices.csv")
