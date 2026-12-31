"""Web dashboard.  Run with: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
import backtest
import data
import portfolio
import sim

st.set_page_config(page_title="Portfolio risk simulator", layout="wide")
st.title("Portfolio risk simulator")

with st.sidebar:
    source = st.radio("Data", ["Demo (invented)", "Real stocks"])
    text = st.text_input("Symbols, separated by commas", "RELIANCE.NS, TCS.NS, INFY.NS")
    amount = st.number_input("Amount invested", 1000, 10_000_000, 100_000, step=1000)
    days = st.slider("Trading days ahead", 5, 504, 252)
    paths = st.slider("Imagined futures", 1000, 20_000, 5000, step=1000)


@st.cache_data(ttl=3600)
def get_prices(tickers):
    return data.download(list(tickers))


if source == "Real stocks":
    tickers = tuple(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))
    if not tickers:
        st.info("Type at least one symbol.")
        st.stop()
    try:
        prices = get_prices(tickers)
    except Exception as e:
        st.error(f"Could not load prices: {e}")
        st.stop()
else:
    prices = data.demo()
    st.warning("Demo data is invented. Choose Real stocks for actual prices.")

with st.sidebar:
    weights = [st.slider(f"Share of {c}", 0, 100, 50) for c in prices.columns]
if sum(weights) == 0:
    st.info("Give at least one stock a share above zero.")
    st.stop()

values = portfolio.simulate(prices, weights, days, paths, np.random.default_rng(42))
var, cvar = sim.risk(values)

a, b, c, d = st.columns(4)
a.metric("Middle result", f"{amount * np.median(values[:, -1]):,.0f}")
b.metric("Chance of loss", f"{(values[:, -1] < 1).mean():.0%}")
c.metric("VaR 95%", f"{amount * max(var, 0):,.0f}", help="Only 5 in 100 futures lose more than this")
d.metric("CVaR 95%", f"{amount * max(cvar, 0):,.0f}", help="Average loss in those worst 5")

st.subheader("Range of futures")
bands = np.percentile(values, [5, 50, 95], axis=0).T * amount
st.line_chart(pd.DataFrame(bands, columns=["bad (5%)", "middle", "good (95%)"]))

st.subheader("How the stocks move together")
returns = np.log(prices).diff().dropna()
st.dataframe(returns.corr().round(2))

st.subheader("Can the risk estimate be trusted?")
w = np.array(weights) / sum(weights)
daily = np.log1p(np.expm1(returns.to_numpy()) @ w)  # assumes rebalancing to these shares daily
table = pd.DataFrame(backtest.run(daily)).T
st.dataframe(table)
st.caption("Breaches: days the loss was worse than the 1-day VaR. p_value below 0.05 means the method is rejected.")
st.caption("A learning project, not financial advice.")
