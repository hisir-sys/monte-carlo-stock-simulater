"""Web dashboard.  Run with: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
import backtest
import charts
import data
import portfolio
import sim

POPULAR = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
           "ITC.NS", "AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "BTC-USD"]

st.set_page_config(page_title="Risk terminal", page_icon="📈", layout="wide")
st.title("📈 Portfolio Risk Terminal")

with st.sidebar:
    source = st.radio("Data", ["Real stocks", "Demo (invented)"], horizontal=True)
    picked = st.multiselect("Stocks", POPULAR, POPULAR[:3])
    extra = st.text_input("Add other symbols (comma separated)")
    amount = st.number_input("Amount invested", 1000, 10_000_000, 100_000, step=1000)
    days = st.slider("Trading days ahead", 5, 504, 252)
    paths = st.slider("Imagined futures", 1000, 20_000, 5000, step=1000)


@st.cache_data(ttl=900)
def get_prices(tickers):
    return data.download(list(tickers))


real_data = False
if source == "Real stocks":
    typed = [t.strip().upper() for t in extra.split(",") if t.strip()]
    tickers = tuple(dict.fromkeys(picked + typed))
    if not tickers:
        st.info("Pick at least one stock.")
        st.stop()
    try:
        prices, real_data = get_prices(tickers), True
    except Exception as e:
        st.error(f"Could not load real prices, showing invented demo data instead. ({e})")
if not real_data:
    prices = data.demo()
    st.warning("These are invented demo prices, not real stocks.")

with st.sidebar:
    weights = [st.slider(f"Share of {c}", 0, 100, 50) for c in prices.columns]
if sum(weights) == 0:
    st.info("Give at least one stock a share above zero.")
    st.stop()


@st.fragment(run_every=60)
def ticker_cards():
    names = list(prices.columns)
    for start in range(0, len(names), 4):
        for column, name in zip(st.columns(4), names[start:start + 4]):
            try:
                now, before = data.latest(name) if real_data else (prices[name].iloc[-1], prices[name].iloc[-2])
                column.metric(name, f"{now:,.2f}", f"{now / before - 1:+.2%}", border=True,
                              chart_data=prices[name].tail(60).tolist())
            except Exception:
                column.metric(name, "no price", border=True)


ticker_cards()

share = np.array(weights) / sum(weights)
history = (prices / prices.iloc[0]) @ share * amount  # buy and hold, start of data
values = portfolio.simulate(prices, weights, days, paths, np.random.default_rng(42))
var, cvar = sim.risk(values)
returns = np.log(prices).diff().dropna()

sim_tab, live_tab, compare_tab, risk_tab, replay_tab, learn_tab = st.tabs(
    ["🔮 Simulate", "⚡ Live", "⚖️ Compare", "🛡️ Risk", "⏪ Replay", "📘 Learn"])

with sim_tab:
    a, b, c, d = st.columns(4)
    a.metric("Middle result", f"{amount * np.median(values[:, -1]):,.0f}", border=True)
    b.metric("Chance of loss", f"{(values[:, -1] < 1).mean():.0%}", border=True)
    c.metric("VaR 95%", f"{amount * max(var, 0):,.0f}", border=True, help="Only 5 in 100 futures lose more")
    d.metric("CVaR 95%", f"{amount * max(cvar, 0):,.0f}", border=True, help="Average loss in those worst 5")
    st.plotly_chart(charts.fan(values * amount))
    st.plotly_chart(charts.outcomes(values[:, -1] * amount, amount, amount * (1 - var)))


@st.fragment(run_every=60)
def live_chart():
    name = st.selectbox("Stock", prices.columns)
    try:
        today = data.intraday(name)
        st.plotly_chart(charts.area(today, f"{name}: latest trading day"))
        st.caption(f"Last price time: {today.index[-1]:%d %b %H:%M}. Refreshes every minute; may be delayed.")
    except Exception:
        st.info("No intraday prices for this stock right now.")


with live_tab:
    if real_data:
        live_chart()
    else:
        st.info("Choose Real stocks to see live prices.")

with compare_tab:
    st.plotly_chart(charts.compare(prices))
    st.dataframe(charts.stats(prices))

with risk_tab:
    st.plotly_chart(charts.drawdown(history))
    st.plotly_chart(charts.heatmap(returns.corr()))
    st.subheader("Can the 1-day risk estimate be trusted?")
    daily = np.log1p(np.expm1(returns.to_numpy()) @ share)  # assumes daily rebalancing
    st.dataframe(pd.DataFrame(backtest.run(daily)).T)
    st.caption("p_value below 0.05 means the method is rejected.")

with replay_tab:
    st.write("Simulate using only older data, then see what really happened.")
    back = st.slider("Start this many trading days ago", 20, min(252, len(prices) - 300), 126)
    old, new = prices.iloc[:-back], prices.iloc[-back - 1:]
    past = portfolio.simulate(old, weights, back, 2000, np.random.default_rng(7))
    actual = (new / new.iloc[0]).to_numpy() @ share
    st.plotly_chart(charts.fan(past * amount, actual * amount))
    low, high = np.percentile(past[:, -1], [5, 95])
    st.write("Reality ended " + ("**inside**" if low <= actual[-1] <= high else "**outside**") + " the 90% range.")

with learn_tab:
    st.markdown("""
- **Monte Carlo:** imagine thousands of futures and count what happens.
- **VaR 95%:** the loss that only 5 in 100 futures exceed.
- **CVaR 95%:** the average loss inside those worst 5.
- **Drawdown:** the fall from an earlier peak.
- **Correlation:** near 1 means stocks move together; near 0 means little link.
- **Backtest:** checking a method against the past.
""")

st.caption("A learning project, not financial advice.")
