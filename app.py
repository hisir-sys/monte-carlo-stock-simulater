"""Web dashboard.  Run with: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
import backtest
import charts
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

sim_tab, compare_tab, replay_tab, live_tab = st.tabs(["Simulate", "Compare", "Replay history", "Live"])

with compare_tab:
    st.plotly_chart(charts.compare(prices))
    st.dataframe(charts.stats(prices))

with replay_tab:
    st.write("Go back in time, simulate using only older data, then see what really happened.")
    back = st.slider("Start this many trading days ago", 20, min(252, len(prices) - 300), 126)
    old, new = prices.iloc[:-back], prices.iloc[-back - 1:]
    past = portfolio.simulate(old, weights, back, 2000, np.random.default_rng(7))
    share = np.array(weights) / sum(weights)
    real = (new / new.iloc[0]).to_numpy() @ share
    st.plotly_chart(charts.fan(past * amount, real * amount))
    low, high = np.percentile(past[:, -1], [5, 95])
    st.write("Reality ended " + ("**inside**" if low <= real[-1] <= high else "**outside**") + " the 90% range.")


@st.fragment(run_every=60)
def live():
    for column, name, w in zip(st.columns(len(prices.columns)), prices.columns, weights):
        try:
            now, before = data.latest(name)
            column.metric(name, f"{now:,.2f}", f"{now / before - 1:+.2%}")
        except Exception:
            column.write(f"{name}: no price right now")


with live_tab:
    if source == "Real stocks":
        st.caption("Refreshes every minute. Yahoo prices can be delayed.")
        live()
    else:
        st.info("Choose Real stocks in the sidebar to see current prices.")

with sim_tab:
    a, b, c, d = st.columns(4)
    a.metric("Middle result", f"{amount * np.median(values[:, -1]):,.0f}")
    b.metric("Chance of loss", f"{(values[:, -1] < 1).mean():.0%}")
    c.metric("VaR 95%", f"{amount * max(var, 0):,.0f}", help="Only 5 in 100 futures lose more than this")
    d.metric("CVaR 95%", f"{amount * max(cvar, 0):,.0f}", help="Average loss in those worst 5")

    st.subheader("Range of futures")
    st.plotly_chart(charts.fan(values * amount))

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
