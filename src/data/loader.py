import yfinance as yf
import pandas as pd
from typing import List, Dict

NIFTY50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BHARTIARTL.NS", "BPCL.NS",
    "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DIVISLAB.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
    "INFY.NS", "ITC.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "LTIM.NS", "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS",
    "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "ULTRACEMCO.NS", "UPL.NS", "WIPRO.NS"
]

INDIA_VIX_TICKER = "^INDIAVIX"

def download_ticker_data(ticker: str, start_date: str = "2020-01-01", end_date: str = None) -> pd.DataFrame:
    """Downloads OHLCV data for a single ticker."""
    print(f"Downloading data for {ticker}...")
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True, multi_level_index=False)
    if df.empty:
        print(f"Warning: No data found for {ticker}")
        return df
    return df

def download_nifty50_data(start_date: str = "2020-01-01", end_date: str = None) -> Dict[str, pd.DataFrame]:
    """Downloads OHLCV data for all Nifty 50 tickers."""
    data = {}
    for ticker in NIFTY50_TICKERS:
        df = download_ticker_data(ticker, start_date, end_date)
        if not df.empty:
            data[ticker] = df
    return data

def download_vix_data(start_date: str = "2020-01-01", end_date: str = None) -> pd.DataFrame:
    """Downloads India VIX data."""
    return download_ticker_data(INDIA_VIX_TICKER, start_date, end_date)
