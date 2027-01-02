"""Get closing prices: real ones from Yahoo Finance, or made-up demo ones."""
import numpy as np
import pandas as pd


def download(tickers, period="3y"):
    """One column of daily closing prices per ticker (needs internet)."""
    import yfinance as yf
    frames = {t: yf.Ticker(t).history(period=period)["Close"] for t in tickers}
    for name, s in frames.items():
        if s.empty:
            raise ValueError(f"no data for {name}; check the symbol")
        s.index = s.index.date  # drop time zones so different markets line up
    prices = pd.DataFrame(frames).sort_index().dropna()
    if len(prices) < 450:
        raise ValueError("need at least 450 shared trading days")
    return prices


def latest(ticker):
    """Most recent price and previous close. Yahoo data can be delayed."""
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
    return float(h.iloc[-1]), float(h.iloc[-2])


def demo(names=("DEMO_A", "DEMO_B", "DEMO_C"), days=1000, seed=42):
    """Invented, correlated, fat-tailed prices."""
    rng = np.random.default_rng(seed)
    n = len(names)
    market = rng.standard_t(4, (days, 1))  # a shock shared by every stock
    own = rng.standard_t(4, (days, n))
    r = 0.0004 + 0.008 * (0.6 * market + 0.8 * own) / np.sqrt(2)
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), columns=list(names))


def intraday(ticker):
    """Today's prices in 5-minute steps (may be delayed)."""
    import yfinance as yf
    return yf.Ticker(ticker).history(period="1d", interval="5m")["Close"].dropna()
