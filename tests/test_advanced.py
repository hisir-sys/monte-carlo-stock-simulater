import numpy as np
from streamlit.testing.v1 import AppTest
import backtest
import data
import portfolio


def test_portfolio_keeps_correlation_and_starts_at_one():
    prices = data.demo()
    v = portfolio.simulate(prices, [1, 0, 0], 1, 200_000, np.random.default_rng(1))
    r = np.diff(np.log(prices["DEMO_A"].to_numpy()))
    assert (v[:, 0] == 1).all()
    assert abs(np.log(v[:, 1]).std() - r.std()) < 0.0002


def test_diversifying_lowers_risk():
    prices = data.demo()
    one = portfolio.simulate(prices, [1, 0, 0], 60, 20_000, np.random.default_rng(2))
    three = portfolio.simulate(prices, [1, 1, 1], 60, 20_000, np.random.default_rng(2))
    assert np.log(three[:, -1]).std() < np.log(one[:, -1]).std()


def test_kupiec():
    assert backtest.kupiec(50, 1000, 0.05) > 0.99
    assert backtest.kupiec(100, 1000, 0.05) < 0.001
    assert backtest.kupiec(0, 1000, 0.05) < 0.001


def test_backtest_on_normal_data():
    r = np.random.default_rng(4).normal(0, 0.01, 3000)
    res = backtest.run(r)["normal"]
    assert abs(res["breaches"] / res["days"] - 0.05) < 0.015


def test_app_runs():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception and len(app.metric) >= 4
